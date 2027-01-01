#pragma once

#include <sp_moe/common/aiu_copy.cuh>
#include <sp_moe/isa/convert.cuh>
#include <sp_moe/isa/memory.cuh>
#include <sp_moe/isa/tc02.cuh>
#include <sp_moe/isa/warp.cuh>

namespace sp_moe::mma {

// Each TC02 instruction updates eight FP32 registers per lane.
struct Accumulator {
    float v[8]{};
};

template <bool FP4, bool FP8_FP4>
struct MmaAtom {
    static_assert(!(FP4 && FP8_FP4));
    // Both K64 FP4 and K32 FP8 fragments consume 32 bytes per row.
    static constexpr int KBytes = 32;

    __device__ __forceinline__ static void fma(Accumulator& acc, uint4 a, uint4 b,
                                              uint32_t asf, uint32_t bsf, int m, int n) {
        isa::mma<FP4, FP8_FP4>(acc.v, a, b, asf, bsf, m, n);
    }
};

// N64 x K64 MXFP4 reserves eight uint4 scale words after 128 weight words.
// A compact transfer needs just two words of deltas; the origin is separate.
template <bool Compact>
constexpr int MXWeightWords = Compact ? 130 : 136;

template <int M, int N, int KBytes, int ChunkBytes, int StageCount, int RowPanels>
struct BlockShape {
    static constexpr int MPanels = RowPanels;
    // Each warp consumes one packed group of four N16 panels.
    static constexpr int NWarps = N / 64;
    static_assert(N % 128 == 0);
    static constexpr int MWarps = M / (16 * RowPanels);
    static constexpr int Threads = NWarps * MWarps * 32;
    static constexpr int NPanels = N / (16 * NWarps);
    static constexpr int Chunk = ChunkBytes;
    static constexpr int BWords = NPanels * 32;
    static constexpr int KGroups = KBytes / Chunk;
    static constexpr int Stages = StageCount <= KGroups + 1 ? StageCount : KGroups + 1;
    static_assert(M % (16 * RowPanels) == 0 && NPanels == 4 && KBytes % Chunk == 0);

    struct Result {
        Accumulator block[RowPanels][NPanels];
    };
};

// AIU consumes one descriptor per warp. Broadcast the base before the K loop.
template <class T>
__device__ __forceinline__ const T* uniform_address(const T* ptr) {
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    return reinterpret_cast<const T*>(uint64_t(isa::first_lane(uint32_t(addr))) |
                                      (uint64_t(isa::first_lane(uint32_t(addr >> 32))) << 32));
}

template <bool Invalidate = true>
__device__ __forceinline__ void wait_tile(const uint32_t* ready, uint32_t epoch) {
    while (isa::load_bypass(ready) != epoch)
        isa::pause();
    if constexpr (Invalidate)
        isa::acquire_device(ready);
    else
        // Avoid __ATOMIC_ACQUIRE, which emits a full CE-L2 wbinv on ppu_15.
        asm volatile("" ::: "memory");
}

template <int Words>
constexpr int copy_width = Words * sizeof(uint4) % 512 == 0 ? 512 : (Words * sizeof(uint4) % 256 == 0 ? 256 : 128);

// Dense FP8 x FP8 uses two K32 slices per stage and no inline scales.
template <int M, int N, int KBytes, int StageCount, int RowPanels, int PacketWidth = 0>
struct DenseProject : BlockShape<M, N, KBytes, 64, StageCount, RowPanels> {
    using Shape = BlockShape<M, N, KBytes, 64, StageCount, RowPanels>;
    using Result = typename Shape::Result;

    struct alignas(128) Stage {
        uint8_t a[M * 64];
        uint4 packets[Shape::NWarps * 2 * Shape::BWords];
    };
    static constexpr int ScratchBytes = sizeof(Stage) * Shape::Stages;

    template <bool RtWeights, int CycleCount, bool TileReady, bool InvalidateReady = true>
    __device__ __forceinline__ static Result run(const uint8_t* a, const uint4* b, int rows, Stage* stages,
                                                const uint32_t* ready, uint32_t epoch) {
        using Activation = copy::ActivationCopy<M, 64, KBytes, M, false, Shape::KGroups>;
        if constexpr (RowPanels == 4 && M >= 128) {
            const int warp = int(isa::first_lane(threadIdx.x / 32));
            const int warp_m = warp % Shape::MWarps;
            const int warp_n = warp / Shape::MWarps;
            const int lane = threadIdx.x % 32;
            a = uniform_address(a);
            b = uniform_address(b);
            rows = isa::first_lane(rows);
            constexpr int PacketWords = 4 * Shape::BWords;
            constexpr uint32_t StageBytes = sizeof(Stage);
            auto* storage_u8 = reinterpret_cast<uint8_t*>(stages);
            auto issue_at = [&](int k, uint32_t stage_b, auto wait_first) {
                auto& stage = *reinterpret_cast<Stage*>(storage_u8 + stage_b);
                if (warp > 0 && warp <= Shape::NWarps / 2) {
                    constexpr int width = PacketWidth ? PacketWidth : (M >= 32 && Shape::NWarps >= 4 && RtWeights ? 64 : 512);
                    copy::WeightCopy<PacketWords, Shape::KGroups, width, RtWeights>::issue(stage.packets, b, warp - 1, k);
                }
                if constexpr (decltype(wait_first)::value)
                    isa::schedule_boundary();
                if (warp == 0) {
                    if constexpr (decltype(wait_first)::value)
                        wait_tile<InvalidateReady>(ready, epoch);
                    Activation::issue(stage, a, nullptr, rows, k);
                }
                isa::commit_group();
            };
            Result result{};
            constexpr int Ahead = Shape::Stages - 1;
            static_assert(Ahead >= 1 && Ahead <= Shape::KGroups);
            issue_at(0, 0u, std::bool_constant<TileReady>{});
            #pragma unroll
            for (int k = 1; k < Ahead; ++k)
                issue_at(k, uint32_t(k) * StageBytes, std::false_type{});
            const uint32_t a_base16 = isa::first_lane(
                (uint32_t(__cvta_generic_to_shared(&stages[0].a[0])) + uint32_t(warp_m * RowPanels * 16 * 64)) >> 4);
            const auto* pair_base0 = reinterpret_cast<const uint8_t*>(stages[0].packets + (warp_n / 2) * PacketWords);
            auto compute_at = [&](uint32_t sb) {
                const auto* packet = reinterpret_cast<const uint4*>(pair_base0 + sb);
                const uint32_t a_k16 = isa::first_lane(a_base16 + (sb >> 4));
                #pragma unroll
                for (int slice = 0; slice < 2; ++slice) {
                    const uint32_t a_sl16 = a_k16 + uint32_t((slice * 32) >> 4);
                    uint4 av[RowPanels];
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m)
                        av[m] = isa::matrix_fragment_addr16<64>(a_sl16 + uint32_t(m * 16 * 64 / 16));
                    const int step = (warp_n % 2) * 2 + slice;
                    const auto* bp = packet + step * Shape::BWords + lane;
                    uint4 bv0 = bp[0], bv1 = bp[32];
                    isa::schedule_boundary();
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(result.block[m][0], av[m], bv0, 0, 0, 0, 0);
                    bv0 = bp[64];
                    isa::schedule_boundary();
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(result.block[m][1], av[m], bv1, 0, 0, 0, 0);
                    bv1 = bp[96];
                    isa::schedule_boundary();
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(result.block[m][2], av[m], bv0, 0, 0, 0, 0);
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(result.block[m][3], av[m], bv1, 0, 0, 0, 0);
                }
            };
            constexpr int Step = Shape::Stages;
            constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
            #pragma unroll 1
            for (int base = 0; base < Steady; base += Step) {
                #pragma unroll
                for (int sl = 0; sl < Step; ++sl) {
                    isa::wait_group<Ahead - 1>();
                    isa::sync_tsm();
                    issue_at(base + sl + Ahead, uint32_t((sl + Ahead) % Shape::Stages) * StageBytes, std::false_type{});
                    compute_at(uint32_t(sl) * StageBytes);
                }
            }
            #pragma unroll 1
            for (int k = Steady; k < Shape::KGroups; ++k) {
                if (k + Ahead <= Shape::KGroups) isa::wait_group<Ahead - 1>();
                else isa::wait_all();
                isa::sync_tsm();
                if (k + Ahead < Shape::KGroups)
                    issue_at(k + Ahead, uint32_t((k + Ahead) % Shape::Stages) * StageBytes, std::false_type{});
                compute_at(uint32_t(k % Shape::Stages) * StageBytes);
            }
            return result;
        }
        auto slot_for = [&](int k) -> Stage& { return stages[k % Shape::Stages]; };
        const int warp = threadIdx.x / 32;
        const int warp_m = warp % Shape::MWarps;
        const int warp_n = warp / Shape::MWarps;
        const int lane = threadIdx.x % 32;

        constexpr int PacketWords = 4 * Shape::BWords;
        auto issue_weights = [&](int k, Stage& stage) {
            if (warp > 0 && warp <= Shape::NWarps / 2 && lane == 0) {
                constexpr int width = PacketWidth ? PacketWidth : (M >= 32 && Shape::NWarps >= 4 && RtWeights ? 64 : 512);
                copy::WeightCopy<PacketWords, Shape::KGroups, width, RtWeights>::issue(stage.packets, b, warp - 1, k);
            }
        };
        auto issue = [&](int k, Stage& stage) {
            if (warp == 0 && lane == 0) {
                if constexpr (TileReady)
                    if (k == 0)
                        wait_tile<InvalidateReady>(ready, epoch);
                Activation::issue(stage, a, nullptr, rows, k);
            }
            issue_weights(k, stage);
            isa::commit_group();
        };
        Result result{};
        constexpr int Ahead = Shape::Stages - 1;
        static_assert(Ahead >= 1 && Ahead <= Shape::KGroups);
        #pragma unroll
        for (int k = 0; k < Ahead; ++k)
            issue(k, slot_for(k));
        auto compute = [&](int k) {
            Stage& stage = slot_for(k);
            const auto* packet = stage.packets + (warp_n / 2) * PacketWords;
            #pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                uint4 av[RowPanels];
                #pragma unroll
                for (int m = 0; m < RowPanels; ++m)
                    av[m] = Activation::load(stage.a, (warp_m * RowPanels + m) * 16, slice);
                const int step = (warp_n % 2) * 2 + slice;
                #pragma unroll
                for (int n = 0; n < Shape::NPanels; ++n) {
                    const uint4 bv = packet[step * Shape::BWords + n * 32 + lane];
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m)
                        MmaAtom<false, false>::fma(result.block[m][n], av[m], bv, 0, 0, 0, 0);
                }
            }
        };
        constexpr int Step = Shape::Stages * CycleCount;
        constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
        for (int base = 0; base < Steady; base += Step) {
            #pragma unroll
            for (int slot = 0; slot < Step; ++slot) {
                isa::wait_group<Ahead - 1>();
                isa::sync_tsm();
                const int k = base + slot;
                issue(k + Ahead, slot_for(slot + Ahead));
                compute(k);
            }
        }
        #pragma unroll
        for (int k = Steady; k < Shape::KGroups; ++k) {
            if (k + Ahead <= Shape::KGroups)
                isa::wait_group<Ahead - 1>();
            else
                isa::wait_all();
            isa::sync_tsm();
            if (k + Ahead < Shape::KGroups)
                issue(k + Ahead, slot_for(k + Ahead));
            compute(k);
        }
        return result;
    }
};

}  // namespace sp_moe::mma
