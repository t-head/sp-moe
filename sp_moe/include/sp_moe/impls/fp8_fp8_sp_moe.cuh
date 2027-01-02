#pragma once

#include <sp_moe/scheduler/fp8_fp8_sp_moe.cuh>
#include <sp_moe/epilogue/fp8_fp8_sp_moe.cuh>
#include <sp_moe/common/block_mma.cuh>

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace sp_moe {

// ============================================================================
// MMA Engines: PTPC FP8xFP8 (FP8Project) and Blockwise 1x128 x 128x128 (FP8BlockwiseProject)
// ============================================================================

namespace mma {

template <int M, int N, int KBytes, int StageCount, int RowPanels, int PacketWidth = 0>
struct FP8Project : BlockShape<M, N, KBytes, 64, StageCount, RowPanels> {
    using Shape = BlockShape<M, N, KBytes, 64, StageCount, RowPanels>;
    using Result = typename Shape::Result;

    struct alignas(128) Stage {
        uint8_t a[M * 64];
        uint4 packets[Shape::NWarps * 2 * Shape::BWords];
    };
    static constexpr int ScratchBytes = sizeof(Stage) * Shape::Stages;

    template <bool RtWeights, int CycleCount, bool WaitTileReady, bool InvalidateReady = false>
    __device__ __forceinline__ static Result run(const uint8_t* a, const uint4* b, int rows, Stage* stages,
                                                 const uint32_t* ready, uint32_t epoch) {
        using Activation = copy::ActivationCopy<M, 64, KBytes, M, false, Shape::KGroups>;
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
            if constexpr (Shape::Threads == 512 && Shape::NWarps == 4) {
                constexpr int width = PacketWidth ? PacketWidth : (M >= 32 && RtWeights ? 64 : 512);
                if (warp == 1)
                    copy::WeightCopy<PacketWords, Shape::KGroups, width, RtWeights>::issue(stage.packets, b, 0, k);
                else if (warp == 8)
                    copy::WeightCopy<PacketWords, Shape::KGroups, width, RtWeights>::issue(stage.packets, b, 1, k);
            } else if (warp > 0 && warp <= Shape::NWarps / 2) {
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
        issue_at(0, 0u, std::bool_constant<WaitTileReady>{});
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
        constexpr int Step = Shape::Stages * CycleCount;
        constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
        #pragma unroll 1
        for (int base = 0; base < Steady; base += Step) {
            #pragma unroll
            for (int sl = 0; sl < Step; ++sl) {
                isa::wait_group<Ahead - 1>();
                isa::sync_tsm();
                issue_at(base + sl + Ahead, uint32_t((sl + Ahead) % Shape::Stages) * StageBytes, std::false_type{});
                compute_at(uint32_t(sl % Shape::Stages) * StageBytes);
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
};

// Blockwise FP8xFP8 (1x128 act x 128x128 weight): accumulates two K64 stages into partial,
// then promotes acc += partial * (sfa * sfb) matching CUTLASS KernelAiuMultistageWithBlockWiseScale.
template <int M, int N, int KBytes, int StageCount, int RowPanels, bool First,
          bool ScaleRowMajor = false, int PacketWidth = 0, bool UseAiuSa = false>
struct FP8BlockwiseProject : BlockShape<M, N, KBytes, 64, StageCount, RowPanels> {
    using Shape = BlockShape<M, N, KBytes, 64, StageCount, RowPanels>;
    using Result = typename Shape::Result;
    static_assert(KBytes % 128 == 0);
    static_assert(!UseAiuSa || (!ScaleRowMajor && Shape::Stages >= 3 && M % 16 == 0));
    static constexpr int KBlocks = KBytes / 128;
    static constexpr int SaStride = M + 1;

    struct alignas(128) StageWithSa {
        uint8_t a[M * 64];
        uint4 packets[Shape::NWarps * 2 * Shape::BWords];
        float sa[M];
    };
    struct alignas(128) StageNoSa {
        uint8_t a[M * 64];
        uint4 packets[Shape::NWarps * 2 * Shape::BWords];
    };
    using Stage = std::conditional_t<UseAiuSa, StageWithSa, StageNoSa>;
    static constexpr int StagesBytes = sizeof(Stage) * Shape::Stages;
    static constexpr int SaTileBytes = UseAiuSa ? 0 : ((KBlocks * SaStride * int(sizeof(float)) + 127) / 128 * 128);
    static constexpr int ScratchBytes = StagesBytes + SaTileBytes;

    // WaitMode: 0 = none, 1 = single-word wait_tile, 2 = bitmask WaitAll across WaitCols W1 columns.
    template <bool RtWeights, int WaitMode, int WaitCols = 0, bool InvalidateReady = false>
    __device__ __forceinline__ static Result run(const uint8_t* a, const float* sa, int sa_stride,
                                                 const uint4* b, const float* sb_gate, const float* sb_up,
                                                 int rows, Stage* stages,
                                                 const uint32_t* ready, uint32_t epoch) {
        using Activation = copy::ActivationCopy<M, 64, KBytes, M, false, Shape::KGroups>;
        const int warp = int(isa::first_lane(threadIdx.x / 32));
        const int warp_m = warp % Shape::MWarps;
        const int warp_n = warp / Shape::MWarps;
        const int lane = threadIdx.x % 32;
        const int row_offset = warp_m * RowPanels * 16;
        a = uniform_address(a);
        b = uniform_address(b);
        const float* sap = UseAiuSa ? uniform_address(sa) : sa;
        rows = isa::first_lane(rows);
        constexpr int PacketWords = 4 * Shape::BWords;
        constexpr uint32_t StageBytes = sizeof(Stage);
        auto* storage_u8 = reinterpret_cast<uint8_t*>(stages);
        auto* sa_tile = reinterpret_cast<float*>(storage_u8 + StagesBytes);

        auto wait_ready = [&]() {
            if constexpr (WaitMode == 1) {
                wait_tile<InvalidateReady>(ready, epoch);
            } else if constexpr (WaitMode == 2) {
                if (lane == 0) {
                    const uint32_t flip = -(epoch & 1u);
                    uint32_t all;
                    do {
                        all = 1u;
                        #pragma unroll
                        for (int word = 0; word < (WaitCols + 31) / 32; ++word) {
                            const uint32_t bits = (word + 1) * 32 <= WaitCols ? 0xffffffffu : (1u << (WaitCols % 32)) - 1u;
                            const uint32_t value = isa::load_bypass(ready + word);
                            all &= value == (bits & ~flip);
                        }
                        if (!all)
                            isa::pause();
                    } while (!all);
                    if constexpr (InvalidateReady)
                        (void)isa::acquire_device(ready);
                    else
                        asm volatile("" ::: "memory");
                }
                __syncwarp();
            }
        };

        auto preload_sa_tile = [&]() {
            if constexpr (!UseAiuSa) {
                for (int idx = int(threadIdx.x); idx < M * KBlocks; idx += Shape::Threads) {
                    if constexpr (ScaleRowMajor) {
                        const int r = idx / KBlocks;
                        const int kb = idx % KBlocks;
                        sa_tile[kb * SaStride + r] = r < rows ? isa::load_bypass(sa + int64_t(r) * sa_stride + kb) : 0.f;
                    } else {
                        const int kb = idx / M;
                        const int r = idx % M;
                        sa_tile[kb * SaStride + r] = r < rows ? isa::load_bypass(sa + int64_t(kb) * sa_stride + r) : 0.f;
                    }
                }
            }
        };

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
                    wait_ready();
                Activation::issue(stage, a, nullptr, rows, k);
                if constexpr (UseAiuSa) {
                    // Load sa[k>>1] on the odd K64 stage (k1) so stage.sa stays live & race-free
                    // through promotion for all Stages >= 3!
                    if ((k & 1) == 1) {
                        isa::copy_linear_tile<M / 16, false, 64, false>(
                            stage.sa, sap + int64_t(k >> 1) * sa_stride, 0, M / 16);
                    }
                }
            }
            isa::commit_group();
        };

        Result acc{};
        constexpr int Ahead = Shape::Stages - 1;
        static_assert(Ahead >= 1 && Ahead <= Shape::KGroups);
        issue_at(0, 0u, std::bool_constant<WaitMode != 0>{});
        #pragma unroll
        for (int k = 1; k < Ahead; ++k)
            issue_at(k, uint32_t(k) * StageBytes, std::false_type{});
        if constexpr (!UseAiuSa && WaitMode == 0)
            preload_sa_tile();

        const uint32_t a_base16 = isa::first_lane(
            (uint32_t(__cvta_generic_to_shared(&stages[0].a[0])) + uint32_t(row_offset * 64)) >> 4);
        const auto* pair_base0 = reinterpret_cast<const uint8_t*>(stages[0].packets + (warp_n / 2) * PacketWords);

        auto compute_slice = [&](uint32_t sb, Result& partial) {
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
                for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(partial.block[m][0], av[m], bv0, 0, 0, 0, 0);
                bv0 = bp[64];
                isa::schedule_boundary();
                #pragma unroll
                for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(partial.block[m][1], av[m], bv1, 0, 0, 0, 0);
                bv1 = bp[96];
                isa::schedule_boundary();
                #pragma unroll
                for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(partial.block[m][2], av[m], bv0, 0, 0, 0, 0);
                #pragma unroll
                for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(partial.block[m][3], av[m], bv1, 0, 0, 0, 0);
            }
        };

        constexpr uint32_t LastStage = uint32_t(Shape::Stages - 1) * StageBytes;
        uint32_t c_stage = 0u;
        uint32_t i_stage = uint32_t(Ahead % Shape::Stages) * StageBytes;
        auto advance = [&](uint32_t s) { return s == LastStage ? 0u : s + StageBytes; };

        #pragma unroll 1
        for (int kb = 0; kb < KBlocks; ++kb) {
            Result partial{};
            // First K64 stage of K128 block.
            const int k0 = 2 * kb;
            if (k0 + Ahead <= Shape::KGroups) isa::wait_group<Ahead - 1>();
            else isa::wait_all();
            isa::sync_tsm();
            if constexpr (!UseAiuSa && WaitMode != 0) {
                if (kb == 0) {
                    preload_sa_tile();
                    isa::sync_tsm();
                }
            }
            if (k0 + Ahead < Shape::KGroups) {
                issue_at(k0 + Ahead, i_stage, std::false_type{});
                i_stage = advance(i_stage);
            }
            const float sfb_g = sb_gate[kb];
            const float sfb_u = First ? sb_up[kb] : 0.f;
            compute_slice(c_stage, partial);
            c_stage = advance(c_stage);

            // Second K64 stage of K128 block.
            const int k1 = k0 + 1;
            const uint32_t c_stage1 = c_stage;
            if (k1 + Ahead <= Shape::KGroups) isa::wait_group<Ahead - 1>();
            else isa::wait_all();
            isa::sync_tsm();
            if (k1 + Ahead < Shape::KGroups) {
                issue_at(k1 + Ahead, i_stage, std::false_type{});
                i_stage = advance(i_stage);
            }
            compute_slice(c_stage1, partial);
            c_stage = advance(c_stage1);

            const float* sa_row = [&]() -> const float* {
                if constexpr (UseAiuSa)
                    return reinterpret_cast<const Stage*>(storage_u8 + c_stage1)->sa + row_offset + (lane >> 2);
                else
                    return sa_tile + kb * SaStride + row_offset + (lane >> 2);
            }();

            // Promote partial accumulators: acc += partial * (sfa * sfb).
            #pragma unroll
            for (int m = 0; m < RowPanels; ++m) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float sa_v = sa_row[m * 16 + r * 8];
                    if constexpr (First) {
                        const float sc_g = sa_v * sfb_g;
                        const float sc_u = sa_v * sfb_u;
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            acc.block[m][n].v[2 * r + 0] = fmaf(partial.block[m][n].v[2 * r + 0], sc_g, acc.block[m][n].v[2 * r + 0]);
                            acc.block[m][n].v[2 * r + 1] = fmaf(partial.block[m][n].v[2 * r + 1], sc_g, acc.block[m][n].v[2 * r + 1]);
                            acc.block[m][n].v[4 + 2 * r + 0] = fmaf(partial.block[m][n].v[4 + 2 * r + 0], sc_g, acc.block[m][n].v[4 + 2 * r + 0]);
                            acc.block[m][n].v[4 + 2 * r + 1] = fmaf(partial.block[m][n].v[4 + 2 * r + 1], sc_g, acc.block[m][n].v[4 + 2 * r + 1]);
                        }
                        #pragma unroll
                        for (int n = 2; n < 4; ++n) {
                            acc.block[m][n].v[2 * r + 0] = fmaf(partial.block[m][n].v[2 * r + 0], sc_u, acc.block[m][n].v[2 * r + 0]);
                            acc.block[m][n].v[2 * r + 1] = fmaf(partial.block[m][n].v[2 * r + 1], sc_u, acc.block[m][n].v[2 * r + 1]);
                            acc.block[m][n].v[4 + 2 * r + 0] = fmaf(partial.block[m][n].v[4 + 2 * r + 0], sc_u, acc.block[m][n].v[4 + 2 * r + 0]);
                            acc.block[m][n].v[4 + 2 * r + 1] = fmaf(partial.block[m][n].v[4 + 2 * r + 1], sc_u, acc.block[m][n].v[4 + 2 * r + 1]);
                        }
                    } else {
                        const float sc = sa_v * sfb_g;
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            acc.block[m][n].v[2 * r + 0] = fmaf(partial.block[m][n].v[2 * r + 0], sc, acc.block[m][n].v[2 * r + 0]);
                            acc.block[m][n].v[2 * r + 1] = fmaf(partial.block[m][n].v[2 * r + 1], sc, acc.block[m][n].v[2 * r + 1]);
                            acc.block[m][n].v[4 + 2 * r + 0] = fmaf(partial.block[m][n].v[4 + 2 * r + 0], sc, acc.block[m][n].v[4 + 2 * r + 0]);
                            acc.block[m][n].v[4 + 2 * r + 1] = fmaf(partial.block[m][n].v[4 + 2 * r + 1], sc, acc.block[m][n].v[4 + 2 * r + 1]);
                        }
                    }
                }
            }
        }
        return acc;
    }
};

// Half-N Blockwise FP8xFP8 (M=128, N=256, Panels=4, 256t, occ=2, vr<=248, STACK=0!):
// Uses 2xK128 double-buffering (4 K64 stages), early K128 prefetch overlapped with seg=1 promotion,
// and optional preloaded sa_tile for Blockwise SE (BWCachedShared128).
template <int M, int N, int KBytes, int RowPanels, bool First, int PacketWidth = 256,
          bool ScaleRowMajor = false, bool PreloadSa = false>
struct FP8BlockwiseHalfNProject : BlockShape<M, N, KBytes, 64, 4, RowPanels> {
    using Shape = BlockShape<M, N, KBytes, 64, 4, RowPanels>;
    using Result = typename Shape::Result;
    static_assert(KBytes % 128 == 0 && M % 16 == 0);
    static constexpr int KBlocks = KBytes / 128;
    static constexpr int SaStride = M + 1;

    struct alignas(128) StageWithSa {
        uint8_t a[M * 64];
        uint4 packets[Shape::NWarps * 2 * Shape::BWords];
        float sa[M];
    };
    struct alignas(128) StageNoSa {
        uint8_t a[M * 64];
        uint4 packets[Shape::NWarps * 2 * Shape::BWords];
    };
    using Stage = std::conditional_t<PreloadSa, StageNoSa, StageWithSa>;
    static constexpr int StagesBytes = sizeof(Stage) * 4;
    static constexpr int SaTileBytes = PreloadSa ? ((KBlocks * SaStride * int(sizeof(float)) + 127) / 128 * 128) : 0;
    static constexpr int ScratchBytes = StagesBytes + SaTileBytes;

    template <bool RtWeights, int WaitMode, int WaitCols = 0, bool InvalidateReady = false>
    __device__ __forceinline__ static Result run(const uint8_t* a, const float* sa, int sa_stride,
                                                 const uint4* b, const float* sb_gate, const float* sb_up,
                                                 int rows, Stage* stages,
                                                 const uint32_t* ready, uint32_t epoch) {
        using Activation = copy::ActivationCopy<M, 64, KBytes, M, false, Shape::KGroups>;
        const int warp = int(isa::first_lane(threadIdx.x / 32));
        const int warp_m = warp % Shape::MWarps;
        const int warp_n = warp / Shape::MWarps;
        const int lane = threadIdx.x % 32;
        const int row_offset = warp_m * RowPanels * 16;
        a = uniform_address(a);
        b = uniform_address(b);
        const float* sap = PreloadSa ? sa : uniform_address(sa);
        rows = isa::first_lane(rows);
        constexpr int PacketWords = 4 * Shape::BWords;
        constexpr uint32_t StageBytes = sizeof(Stage);
        auto* storage_u8 = reinterpret_cast<uint8_t*>(stages);
        auto* sa_tile = reinterpret_cast<float*>(storage_u8 + StagesBytes);

        auto wait_ready = [&]() {
            if constexpr (WaitMode == 1) {
                wait_tile<InvalidateReady>(ready, epoch);
            } else if constexpr (WaitMode == 2) {
                if (lane == 0) {
                    const uint32_t flip = -(epoch & 1u);
                    uint32_t all;
                    do {
                        all = 1u;
                        #pragma unroll
                        for (int word = 0; word < (WaitCols + 31) / 32; ++word) {
                            const uint32_t bits = (word + 1) * 32 <= WaitCols ? 0xffffffffu : (1u << (WaitCols % 32)) - 1u;
                            const uint32_t value = isa::load_bypass(ready + word);
                            all &= value == (bits & ~flip);
                        }
                        if (!all)
                            isa::pause();
                    } while (!all);
                    if constexpr (InvalidateReady)
                        (void)isa::acquire_device(ready);
                    else
                        asm volatile("" ::: "memory");
                }
                __syncwarp();
            }
        };

        auto preload_sa_tile = [&]() {
            if constexpr (PreloadSa) {
                for (int idx = int(threadIdx.x); idx < M * KBlocks; idx += Shape::Threads) {
                    if constexpr (ScaleRowMajor) {
                        const int r = idx / KBlocks;
                        const int kb = idx % KBlocks;
                        sa_tile[kb * SaStride + r] = r < rows ? isa::load_bypass(sa + int64_t(r) * sa_stride + kb) : 0.f;
                    } else {
                        const int kb = idx / M;
                        const int r = idx % M;
                        sa_tile[kb * SaStride + r] = r < rows ? isa::load_bypass(sa + int64_t(kb) * sa_stride + r) : 0.f;
                    }
                }
            }
        };

        auto issue_k128 = [&](int kb, int buf, auto wait_first) {
            const uint32_t sb0 = uint32_t(buf * 2) * StageBytes;
            const uint32_t sb1 = sb0 + StageBytes;
            auto& s0 = *reinterpret_cast<Stage*>(storage_u8 + sb0);
            auto& s1 = *reinterpret_cast<Stage*>(storage_u8 + sb1);
            const int k0 = kb * 2;
            const int k1 = k0 + 1;
            if (warp > 0 && warp <= Shape::NWarps / 2) {
                constexpr int width = PacketWidth ? PacketWidth : 256;
                copy::WeightCopy<PacketWords, Shape::KGroups, width, RtWeights>::issue(s0.packets, b, warp - 1, k0);
                copy::WeightCopy<PacketWords, Shape::KGroups, width, RtWeights>::issue(s1.packets, b, warp - 1, k1);
            }
            if constexpr (decltype(wait_first)::value)
                isa::schedule_boundary();
            if (warp == 0) {
                if constexpr (decltype(wait_first)::value)
                    wait_ready();
                Activation::issue(s0, a, nullptr, rows, k0);
                Activation::issue(s1, a, nullptr, rows, k1);
                if constexpr (!PreloadSa) {
                    isa::copy_linear_tile<M / 16, false, 64, false>(
                        s1.sa, sap + int64_t(kb) * sa_stride, 0, M / 16);
                }
            }
            isa::commit_group();
        };

        Result acc{};
        issue_k128(0, 0, std::bool_constant<WaitMode != 0>{});
        if constexpr (KBlocks > 1)
            issue_k128(1, 1, std::false_type{});
        if constexpr (PreloadSa && WaitMode == 0)
            preload_sa_tile();

        const uint32_t a_base16 = isa::first_lane(
            (uint32_t(__cvta_generic_to_shared(&stages[0].a[0])) + uint32_t(row_offset * 64)) >> 4);
        const auto* pair_base0 = reinterpret_cast<const uint8_t*>(stages[0].packets + (warp_n / 2) * PacketWords);

        #pragma unroll 1
        for (int kb = 0; kb < KBlocks; ++kb) {
            const int buf = kb & 1;
            const uint32_t sb0 = uint32_t(buf * 2) * StageBytes;
            const uint32_t sb1 = sb0 + StageBytes;
            if (kb + 1 < KBlocks) isa::wait_group<1>();
            else isa::wait_all();
            isa::sync_tsm();
            if constexpr (PreloadSa && WaitMode != 0) {
                if (kb == 0) {
                    preload_sa_tile();
                    isa::sync_tsm();
                }
            }
            const float* sa_row = [&]() -> const float* {
                if constexpr (PreloadSa)
                    return sa_tile + kb * SaStride + row_offset + (lane >> 2);
                else
                    return reinterpret_cast<const Stage*>(storage_u8 + sb1)->sa + row_offset + (lane >> 2);
            }();
            const float sfb_g = sb_gate[kb];
            const float sfb_u = First ? sb_up[kb] : sfb_g;

            #pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                Accumulator part[RowPanels][2]{};
                #pragma unroll
                for (int st = 0; st < 2; ++st) {
                    const uint32_t sb = st ? sb1 : sb0;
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
                        const auto* bp = packet + step * Shape::BWords + lane + seg * 64;
                        uint4 bv0 = bp[0], bv1 = bp[32];
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(part[m][0], av[m], bv0, 0, 0, 0, 0);
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m) MmaAtom<false, false>::fma(part[m][1], av[m], bv1, 0, 0, 0, 0);
                    }
                }
                if (seg == 0) {
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) {
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const float sc = sa_row[m * 16 + r * 8] * sfb_g;
                            #pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                acc.block[m][n].v[2 * r + 0] = fmaf(part[m][n].v[2 * r + 0], sc, acc.block[m][n].v[2 * r + 0]);
                                acc.block[m][n].v[2 * r + 1] = fmaf(part[m][n].v[2 * r + 1], sc, acc.block[m][n].v[2 * r + 1]);
                                acc.block[m][n].v[4 + 2 * r + 0] = fmaf(part[m][n].v[4 + 2 * r + 0], sc, acc.block[m][n].v[4 + 2 * r + 0]);
                                acc.block[m][n].v[4 + 2 * r + 1] = fmaf(part[m][n].v[4 + 2 * r + 1], sc, acc.block[m][n].v[4 + 2 * r + 1]);
                            }
                        }
                    }
                } else {
                    float scv[RowPanels][2];
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) {
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            scv[m][r] = sa_row[m * 16 + r * 8] * sfb_u;
                    }
                    // Overlap next K128 AIU prefetch with seg=1 promotion FMAs!
                    isa::sync_tsm();
                    if (kb + 2 < KBlocks)
                        issue_k128(kb + 2, buf, std::false_type{});
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) {
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const float sc = scv[m][r];
                            #pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                acc.block[m][n + 2].v[2 * r + 0] = fmaf(part[m][n].v[2 * r + 0], sc, acc.block[m][n + 2].v[2 * r + 0]);
                                acc.block[m][n + 2].v[2 * r + 1] = fmaf(part[m][n].v[2 * r + 1], sc, acc.block[m][n + 2].v[2 * r + 1]);
                                acc.block[m][n + 2].v[4 + 2 * r + 0] = fmaf(part[m][n].v[4 + 2 * r + 0], sc, acc.block[m][n + 2].v[4 + 2 * r + 0]);
                                acc.block[m][n + 2].v[4 + 2 * r + 1] = fmaf(part[m][n].v[4 + 2 * r + 1], sc, acc.block[m][n + 2].v[4 + 2 * r + 1]);
                            }
                        }
                    }
                }
            }
        }
        return acc;
    }
};

}  // namespace mma

// ============================================================================
// Shared Expert Tile Runner (PTPC and Blockwise)
// ============================================================================

template <bool First, int Rows, typename Project, int Cycles, bool Coalesce = false, bool StageStore = Coalesce,
          bool RtWeights = true>
__device__ __forceinline__ void run_shared_tile(const Launch& p, int tile, int column, uint8_t* memory,
                                                const uint32_t* ready = nullptr, uint32_t expected = 0) {
    constexpr int K = First ? H : I;
    const int base = tile * Rows;
    const int rows = min(Rows, p.tokens - base);
    const auto* a = (First ? p.shared_x : p.shared_mid) + int64_t(base) * K;
    const int task = column * Project::NWarps;
    const auto* b = (First ? p.shared_w1 : p.shared_w2) + task * (K / 32) * Project::BWords;
    auto project = [&](auto* shape) {
        using P = std::remove_pointer_t<decltype(shape)>;
        static_assert(P::Threads == Project::Threads && P::ScratchBytes <= Project::ScratchBytes);
        const auto acc = P::template run<RtWeights, Cycles, !First, false>(
            a, b, rows, reinterpret_cast<typename P::Stage*>(memory), ready, expected);
        shared_epilogue<First, P, Coalesce, StageStore>(p, acc, rows, base, task, memory);
    };
    if constexpr (Rows == 128 && Project::MPanels == 4) {
        using Half = mma::DenseProject<64, Project::NWarps * 64, K, Project::Stages, 2>;
        if (rows <= 64)
            return project(static_cast<Half*>(nullptr));
    }
    project(static_cast<Project*>(nullptr));
}

template <bool First, int Rows, typename Project, bool RtWeights = true>
__device__ __forceinline__ void run_shared_tile_blockwise(const Launch& p, int tile, int column, uint8_t* memory,
                                                          const uint32_t* ready = nullptr, uint32_t expected = 0) {
    constexpr int K = First ? H : I;
    constexpr int KBlocks = K / 128;
    const int base = tile * Rows;
    const int rows = min(Rows, p.tokens - base);
    const auto* a = (First ? p.shared_x : p.shared_mid) + int64_t(base) * K;
    const int task = column * Project::NWarps;
    const auto* b = (First ? p.shared_w1 : p.shared_w2) + task * (K / 32) * Project::BWords;
    const int warp_n = (threadIdx.x / 32) / Project::MWarps;
    const float* sa = First ? (p.shared_x_sf + int64_t(base) * KBlocks) : (p.shared_mid_sf + base);
    const int sa_stride = First ? KBlocks : p.capacity;
    const float* sb_gate = First
        ? (p.shared_w1_sf + int64_t(column) * KBlocks)
        : (p.shared_w2_sf + int64_t((task + warp_n) / 2) * KBlocks);
    const float* sb_up = First ? (sb_gate + int64_t(I / 128) * KBlocks) : nullptr;
    const auto acc = Project::template run<RtWeights, First ? 0 : 1, 0, false>(
        a, sa, sa_stride, b, sb_gate, sb_up, rows,
        reinterpret_cast<typename Project::Stage*>(memory), ready, expected);
    if constexpr (First)
        shared_activation_blockwise_staged<Rows, Project>(p, acc, rows, base, column, memory);
    else
        shared_store_blockwise_staged<Project>(p, acc, rows, base, column, memory);
}

// ============================================================================
// Routing, Input Packing, and Dispatch
// ============================================================================

__device__ __forceinline__ uint32_t* route_bank(const Launch& p, int dest, int source, uint32_t epoch) {
    auto* ptr = reinterpret_cast<uint32_t*>(p.peers[dest] + p.options.routes_offset);
    const int words = 2 * (Experts / p.ranks) + p.capacity * TopK;
    return ptr + (int64_t(epoch & 1u) * p.ranks + source) * words;
}

__device__ __forceinline__ uint32_t pack_total_work(const Launch& p) {
    if constexpr (Blockwise)
        return uint32_t(p.tokens) * (H / 256);
    else
        return uint32_t(p.tokens);
}

__device__ __noinline__ void pack_batches(const bf16* input, uint8_t* x, float* sf,
                                          uint32_t total, uint32_t* counts) {
    const uint32_t warps = blockDim.x / 32;
    const uint32_t batch = Blockwise ? warps * 2 : warps;
    __shared__ uint32_t claim;
    uint32_t completed = 0;
    for (;;) {
        if (!threadIdx.x)
            claim = atomicAdd(counts, batch);
        isa::sync_tsm();
        const uint32_t first = claim;
        if (first >= total)
            break;
        if constexpr (Blockwise) {
            const auto* in4 = reinterpret_cast<const uint4*>(input);
            auto* out2 = reinterpret_cast<uint2*>(x);
            #pragma unroll
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t i = first + j * warps + threadIdx.x / 32;
                if (i < total)
                    pack_input_blockwise_stripe(in4, out2, sf, i);
            }
        } else {
            const uint32_t row = first + threadIdx.x / 32;
            if (row < total) {
                const int64_t off = int64_t(row) * H;
                quantize_row_ptpc<1, H>(input + off, x + off, sf + row);
            }
        }
        completed += min(batch, total - first);
        isa::sync_tsm();
    }
    if (completed) {
        isa::wait_stores();
        __syncwarp();
        if (threadIdx.x % 32 == 0)
            isa::fence_system_uncached();
        __syncthreads();
        if (!threadIdx.x)
            atomicAdd(counts + 1, completed);
    }
}

__device__ __forceinline__ void prepare_input(const Launch& p) {
    auto* local = p.peers[p.rank];
    pack_batches(p.input, local + p.x_offset, reinterpret_cast<float*>(local + p.sf_offset),
                 pack_total_work(p), p.route_counts);
}

__device__ __forceinline__ bool wait_external_pack(const Launch& p, int t) {
    __shared__ uint32_t pack_done;
    if (!t) {
        const uint32_t expected = pack_total_work(p);
        uint32_t done = 0;
        for (int spins = 0; spins < 256; ++spins) {
            if (isa::load_bypass(p.route_counts + 1) == expected) {
                done = 1;
                break;
            }
            if (spins >= 32 && isa::load_bypass(p.route_counts) == 0)
                break;
            isa::pause();
        }
        pack_done = done;
    }
    __syncthreads();
    return pack_done != 0;
}

struct RoutePacket {
    static constexpr int SlotBits = 4;
    static constexpr int Limit = 1 << SlotBits;
    static constexpr int ExpertBits = CompactExperts <= 16 ? 4 : 6;
    static constexpr int EntryBits = SlotBits + ExpertBits;
    static constexpr int Inline = 24 / EntryBits;
    static constexpr uint32_t ListTag = 3u << 27;
    static constexpr int TagBits = 3;
    static constexpr uint32_t TagMask = (1u << TagBits) - 1;
    static_assert(ReturnPeerShift == 26 && (Limit << 24) < ListTag);

    uint32_t payload;

    __device__ __forceinline__ int size() const {
        return payload >= ListTag ? payload & ~ListTag : payload >> 24;
    }

    __device__ __forceinline__ uint32_t entry(const uint32_t* in, int idx) const {
        if (idx >= Inline || payload >= ListTag)
            return isa::load_bypass(in + idx);
        const uint32_t bits = (payload >> (EntryBits * idx)) & ((1u << EntryBits) - 1);
        return ((bits >> SlotBits) << ReturnPeerShift) | (bits & (Limit - 1));
    }

    template <int Threads, bool SkipLargePack = false>
    __device__ static __forceinline__ RoutePacket exchange(const Launch& p, uint32_t epoch, int src,
                                                           uint32_t* sent) {
        constexpr int Peers = CompactRanks, Local = CompactExperts;
        static_assert(Local <= (1 << ExpertBits) && Threads % Peers == 0 && Threads / Peers >= Inline);
        constexpr int Team = Threads / Peers;
        constexpr int SendBufCols = (Threads == 512 && Peers <= 64)
                                        ? (Peers <= 8 ? 1024 : Peers <= 16 ? 512 : Peers <= 32 ? 256 : 128) : 0;
        __shared__ uint32_t heads[Peers][Inline], inbox[Peers];
        __shared__ __align__(16) uint32_t send_buf[SendBufCols ? Peers : 1][SendBufCols ? SendBufCols : 1];
        const auto* ids = p.topk_idx;
        const int t = threadIdx.x;
        const int routes = p.tokens * TopK;
        uint32_t word = 0;
        if (routes <= Limit) {
            if (t < 32) {
                bool spill = false;
                if (t < routes) {
                    const uint64_t e = uint64_t(isa::load_bypass(ids + t));
                    if (e < Experts) {
                        const int dst = int(e) / Local;
                        const uint32_t off = atomicAdd(sent + dst, 1u);
                        const uint32_t expert = uint32_t(e) % Local;
                        if (off < Inline) {
                            heads[dst][off] = (expert << SlotBits) | t;
                        } else {
                            spill = true;
                            isa::store_bypass(route_bank(p, dst, p.rank, epoch) + off, (expert << ReturnPeerShift) | t);
                        }
                    }
                }
                __syncwarp();
                if (__ballot_sync(0xffffffffu, spill)) {
                    isa::wait_remote_stores();
                    __syncwarp();
                    if (t == 0)
                        isa::fence_system_uncached();
                    __syncwarp();
                }
            }
            if constexpr (Peers > 32)
                __syncthreads();
            if (t < Peers) {
                const unsigned size = sent[t];
                word = size << 24;
                #pragma unroll
                for (int j = 0; j < Inline; ++j)
                    if (j < size)
                        word |= heads[t][j] << (j * EntryBits);
            }
        } else {
            uint64_t current = t < routes ? uint64_t(isa::load_bypass(ids + t)) : uint64_t(Experts);
            for (int j = t; j < routes; j += Threads) {
                const uint64_t e = current;
                if (j + Threads < routes)
                    current = uint64_t(isa::load_bypass(ids + j + Threads));
                if (e < Experts) {
                    const int dst = int(e) / Local;
                    const uint32_t off = atomicAdd(sent + dst, 1u);
                    const uint32_t packed = (uint32_t(e) % Local << ReturnPeerShift) | j;
                    if constexpr (SendBufCols > 0) {
                        if (off < SendBufCols)
                            send_buf[dst][off] = packed;
                        else
                            isa::store_bypass(route_bank(p, dst, p.rank, epoch) + off, packed);
                    } else {
                        isa::store_bypass(route_bank(p, dst, p.rank, epoch) + off, packed);
                    }
                }
            }
            if constexpr (SendBufCols > 0) {
                __syncthreads();
                const int lane_in_team = t % Team;
                const uint32_t buffered = min(sent[src], uint32_t(SendBufCols));
                auto* out = route_bank(p, src, p.rank, epoch);
                if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
                    const uint32_t quads = buffered >> 2;
                    auto* out4 = reinterpret_cast<uint4*>(out);
                    const auto* buf4 = reinterpret_cast<const uint4*>(send_buf[src]);
                    for (uint32_t q_i = uint32_t(lane_in_team); q_i < quads; q_i += uint32_t(Team))
                        isa::store_bypass(out4 + q_i, buf4[q_i]);
                    for (uint32_t i = (quads << 2) + uint32_t(lane_in_team); i < buffered; i += uint32_t(Team))
                        isa::store_bypass(out + i, send_buf[src][i]);
                } else {
                    for (uint32_t i = uint32_t(lane_in_team); i < buffered; i += uint32_t(Team))
                        isa::store_bypass(out + i, send_buf[src][i]);
                }
                isa::wait_stores();
            }
            isa::wait_remote_stores();
            __syncwarp();
            if (t % 32 == 0)
                isa::fence_system_uncached();
            __syncthreads();
            if (t < Peers)
                word = sent[t] | ListTag;
        }
        if (p.input) {
            if (!SkipLargePack || p.tokens < 64 || !wait_external_pack(p, t))
                prepare_input(p);
            if (!t) {
                const uint32_t expected = pack_total_work(p);
                while (isa::load_bypass(p.route_counts + 1) != expected)
                    isa::pause();
                asm volatile("" ::: "memory");
            }
            __syncthreads();
        }
        if (t < Peers) {
            const uint32_t tag = epoch & TagMask;
            comm::publish_epoch(header(p, t).arrivals[epoch & 1u] + p.rank, (word << TagBits) | tag);
            const auto* flag = header(p, p.rank).arrivals[epoch & 1u] + t;
            while (((word = isa::load_bypass(flag)) & TagMask) != tag)
                isa::pause();
            inbox[t] = word >> TagBits;
        }
        __syncthreads();
        asm volatile("" ::: "memory");
        return {inbox[src]};
    }
};

__device__ __forceinline__ void wait_for(const uint32_t* word, uint32_t expected) {
    while (isa::load_bypass(word) != expected)
        isa::pause();
    (void)isa::acquire_device(word);
}

__device__ __forceinline__ uint32_t arrive(uint32_t* word, uint32_t count = 1) {
    return isa::fetch_add_device(word, count);
}

__device__ __forceinline__ void trace_unit(const Launch& p, int role) {
    if (p.options.placement && threadIdx.x == 0) {
        if (role == 0 && blockIdx.x == 0)
            p.options.placement[21] = gridDim.x;
        const uint32_t unit = isa::unit_id();
        if (unit < 128)
            atomicOr(p.options.placement + role * 4 + unit / 32, 1u << (unit % 32));
    }
}

__device__ __forceinline__ uint32_t next_epoch(const Launch& p) {
    const uint32_t previous = isa::load_bypass(header(p, p.rank).outputs_ready + p.rank);
    return previous == 0xffffffffu ? 2u : previous + 1u;
}

__device__ __forceinline__ void dispatch_sync(Queues& q, unsigned phase) {
    isa::wait_stores();
    __syncthreads();
    if (threadIdx.x == 0) {
        arrive(&q.arrived);
        while (isa::load_bypass(&q.arrived) < phase * gridDim.x)
            isa::pause();
        (void)isa::acquire_device(&q.arrived);
    }
    __syncthreads();
}

__device__ __forceinline__ void begin(const Launch& p, Queues& q, uint32_t epoch) {
    const int t = threadIdx.x;
    if (blockIdx.x == 0) {
        if (t == 0) {
            q.arrived = q.tiles = q.metadata = q.total = 0;
            q.active = q.peak = q.shallow = q.w1_ticket = q.ready = q.pull = q.w2_ticket = 0;
            isa::release_device(&q.start, epoch);
        }
    } else if (t == 0) {
        wait_for(&q.start, epoch);
    }
    __syncthreads();
}

__device__ __forceinline__ void publish_routes(const Launch& p, Queues& q, uint32_t epoch) {
    const int local = Experts / p.ranks;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    const int n = p.tokens * TopK;
    auto* counts = p.route_counts;
    auto* starts = counts + Experts;
    if (p.input) {
        auto* src = p.peers[p.rank];
        if constexpr (Blockwise) {
            for (uint32_t i = tid / 32; i < uint32_t(p.tokens) * (H / 256); i += step / 32)
                pack_input_blockwise_stripe(reinterpret_cast<const uint4*>(p.input),
                                            reinterpret_cast<uint2*>(src + p.x_offset),
                                            reinterpret_cast<float*>(src + p.sf_offset), i);
        } else {
            for (int row = tid / 32; row < p.tokens; row += step / 32) {
                const int64_t off = int64_t(row) * H;
                quantize_row_ptpc<1, H>(p.input + off, src + p.x_offset + off,
                                        reinterpret_cast<float*>(src + p.sf_offset) + row);
            }
        }
        isa::wait_stores();
    }
    const auto* ids = p.topk_idx;
    for (int e = tid; e < Experts; e += step)
        isa::store_bypass(counts + e, 0u);
    dispatch_sync(q, 1);
    for (int j = tid; j < n; j += step) {
        const uint64_t e = uint64_t(isa::load_bypass(ids + j));
        if (e < Experts)
            isa::store_bypass(p.route_index + j, uint64_t(atomicAdd(counts + e, 1u)));
    }
    dispatch_sync(q, 2);
    for (int dst = tid; dst < p.ranks; dst += step) {
        auto* out = route_bank(p, dst, p.rank, epoch);
        uint32_t cursor = 0;
        for (int i = 0; i < local; ++i) {
            const int e = dst * local + i;
            const uint32_t count = isa::load_bypass(counts + e);
            isa::store_bypass(starts + e, cursor);
            isa::store_bypass(out + 2 * i, cursor);
            isa::store_bypass(out + 2 * i + 1, count);
            cursor += count;
        }
    }
    dispatch_sync(q, 3);
    for (int j = tid; j < n; j += step) {
        const uint64_t e = uint64_t(isa::load_bypass(ids + j));
        if (e < Experts) {
            const int pos = isa::load_bypass(starts + e) + isa::load_bypass(p.route_index + j);
            isa::store_bypass(route_bank(p, e / local, p.rank, epoch) + 2 * local + pos, uint32_t(j));
        }
    }
    isa::wait_remote_stores();
    __syncwarp();
    if (threadIdx.x % 32 == 0)
        isa::fence_system_uncached();
    dispatch_sync(q, 4);
    for (int peer = tid; peer < p.ranks; peer += step) {
        auto* flag = header(p, peer).arrivals[epoch & 1u] + p.rank;
        comm::publish_epoch(flag, epoch);
    }
    for (int peer = tid; peer < p.ranks; peer += step) {
        const auto* flag = header(p, p.rank).arrivals[epoch & 1u] + peer;
        while (isa::acquire(flag) != epoch)
            isa::pause();
    }
    dispatch_sync(q, 5);
}

__device__ __forceinline__ uint32_t* expert_ends(const Launch& p) {
    return p.role_meta + 16;
}

template <int Rows>
__device__ __forceinline__ void snapshot(const Launch& p, Queues& q, uint32_t epoch) {
    const int local = Experts / p.ranks;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    auto* ends = expert_ends(p);
    auto* blocks = ends + local;
    for (int e = tid; e < local; e += step) {
        uint32_t rows = 0;
        for (int rank = 0; rank < p.ranks; ++rank) {
            const auto* src = route_bank(p, p.rank, rank, epoch) + 2 * e;
            const int i = e * p.ranks + rank;
            isa::store_bypass(p.route_counts + Experts + i, isa::load_bypass(src) - rows);
            rows += isa::load_bypass(src + 1);
            isa::store_bypass(p.route_counts + i, rows);
        }
        isa::store_bypass(ends + e, rows);
    }
    dispatch_sync(q, 6);
    if (tid == 0) {
        uint32_t total = 0, tiles = 0, active = 0, peak = 0, shallow = 0;
        for (int e = 0; e < local; ++e) {
            const uint32_t count = isa::load_bypass(ends + e);
            total += count;
            active += count != 0;
            peak = max(peak, count);
            shallow |= count != 0 && count <= Rows;
            isa::store_bypass(ends + e, total);
            isa::store_bypass(blocks + e, tiles);
            tiles += (count + Rows - 1) / Rows;
        }
        isa::store_bypass(&q.total, total);
        isa::store_bypass(&q.tiles, tiles);
        isa::store_bypass(&q.active, active);
        isa::store_bypass(&q.peak, peak);
        isa::store_bypass(&q.shallow, shallow);
    }
    dispatch_sync(q, 7);
    for (int e = tid; e < local; e += step) {
        const int start = isa::load_bypass(blocks + e);
        const int count = isa::load_bypass(ends + e) - (e ? isa::load_bypass(ends + e - 1) : 0);
        if (p.stats)
            p.stats[e] += count;
        for (int off = 0; off < count; off += Rows) {
            const int idx = start + off / Rows;
            isa::store_bypass(&p.tiles[idx].expert, e);
            isa::store_bypass(&p.tiles[idx].rows, min(Rows, count - off));
        }
    }
    const int live = min(int(isa::load_bypass(&q.tiles)), p.options.ring_rows / Rows);
    for (int idx = tid; idx < live; idx += step) {
        isa::store_bypass(p.tile_ready + idx, 0u);
        isa::store_bypass(p.options.retired + 2 * idx, 0u);
        isa::store_bypass(p.options.retired + 2 * idx + 1, 0u);
        for (int w = 0; w < MaskWords; ++w)
            isa::store_bypass(p.finished_first + idx * MaskWords + w, 0u);
    }
    dispatch_sync(q, 8);
    if (tid == 0)
        isa::release_device(&q.metadata, epoch);
}

template <int Threads>
__device__ __forceinline__ bool light_pull(int tiles, int total) {
    constexpr int Warps = Threads / 32;
    return Threads == 256 && tiles <= 2 * Warps && total <= tiles * (Warps * 3 / 4);
}

template <int Rows, int DispatchThreads, ExpertOrder Order, int Groups>
__device__ __forceinline__ void compact_routes(const Launch& p, Queues& q) {
    constexpr int Local = CompactExperts, Peers = CompactRanks;
    constexpr bool PerWarpHist = (Peers * Local <= 512 && Local <= 64 && DispatchThreads == 512);
    const int t = threadIdx.x;
    __shared__ uint32_t owner_epoch, sent[Peers];
    __shared__ uint32_t count[Local], cursor[Local], base[Local], starts[Local];
    __shared__ uint32_t warp_cnt[PerWarpHist ? Peers : 1][PerWarpHist ? Local : 1];
    if (t < Peers)
        sent[t] = 0;
    if (t < Local)
        count[t] = 0;
    if constexpr (PerWarpHist) {
        for (int i = t; i < Peers * Local; i += DispatchThreads)
            (&warp_cnt[0][0])[i] = 0;
    }
    if (t == 0) {
        const bool owner = atomicInc(&q.arrived, gridDim.x - 1) == 0;
        const uint32_t epoch = next_epoch(p);
        if (owner) {
            isa::store_bypass(&q.start, epoch);
            isa::store_bypass(&q.w1_ticket, 0u);
            isa::store_bypass(&q.ready, 0u);
            isa::store_bypass(&q.pull, 0u);
            isa::store_bypass(&q.w2_ticket, 0u);
        } else if (!p.input) {
            mma::wait_tile<false>(&q.metadata, epoch);
        }
        owner_epoch = owner ? epoch : 0;
    }
    __syncthreads();
    const uint32_t epoch = owner_epoch;
    if (!epoch) {
        if (p.input) {
            if (Rows < 96 || p.tokens < 64 || !wait_external_pack(p, t))
                prepare_input(p);
            if (!t)
                mma::wait_tile<false>(&q.metadata, next_epoch(p));
            __syncthreads();
        }
        return;
    }
    constexpr int Team = DispatchThreads / Peers;
    const int src = t / Team;
    const auto* in = route_bank(p, p.rank, src, epoch);
    const auto packet = RoutePacket::exchange<DispatchThreads, Rows >= 96>(p, epoch, src, sent);
    const int n = packet.size();
    constexpr int CacheEntries = Rows >= 64 ? 12 : Rows >= 48 ? 4 : 1;
    const int lane_in_team = t % Team;
    uint32_t cached[CacheEntries];
    uint32_t* const hist_bins = [&]() -> uint32_t* {
        if constexpr (PerWarpHist)
            return warp_cnt[src];
        else
            return count;
    }();
    #pragma unroll
    for (int c = 0; c < CacheEntries; ++c) {
        const int i = lane_in_team + c * Team;
        if (i < n) {
            const uint32_t e = c == 0 ? packet.entry(in, i) : isa::load_bypass(in + i);
            cached[c] = e;
            atomicAdd(hist_bins + (e >> ReturnPeerShift), 1u);
        }
    }
    for (int i = lane_in_team + CacheEntries * Team; i < n; i += Team)
        atomicAdd(hist_bins + (isa::load_bypass(in + i) >> ReturnPeerShift), 1u);
    __syncthreads();

    constexpr int Waves = (Local + 31) / 32;
    __shared__ uint32_t wave_sums[Waves][5];
    if (t < Waves * 32) {
        uint32_t rows = 0;
        if constexpr (PerWarpHist) {
            if (t < Local) {
                uint32_t sum = 0;
                #pragma unroll
                for (int s = 0; s < Peers; ++s) {
                    const uint32_t c = warp_cnt[s][t];
                    warp_cnt[s][t] = sum;
                    sum += c;
                }
                count[t] = sum;
                rows = sum;
            }
        } else {
            rows = t < Local ? count[t] : 0;
        }
        uint32_t total = rows;
        uint32_t tiles = (rows + Rows - 1) / Rows;
        uint32_t peak = rows;
        const int lane = t % 32;
        #pragma unroll
        for (int i = 1; i < 32; i *= 2) {
            const uint32_t off = __shfl_up_sync(0xffffffff, total, i);
            const uint32_t blocks = __shfl_up_sync(0xffffffff, tiles, i);
            if (lane >= i) {
                total += off;
                tiles += blocks;
            }
            peak = max(peak, __shfl_xor_sync(0xffffffff, peak, i));
        }
        const auto active = __ballot_sync(0xffffffffu, rows != 0);
        const auto shallow = __ballot_sync(0xffffffffu, rows != 0 && rows <= Rows);
        if (lane == 31) {
            auto* w = wave_sums[t / 32];
            w[0] = total;
            w[1] = tiles;
            w[2] = peak;
            w[3] = __popc(active);
            w[4] = shallow;
        }
        if (t < Local) {
            cursor[t] = total;
            base[t] = tiles - (rows + Rows - 1) / Rows;
        }
        if constexpr (Order != ExpertOrder::Natural && Waves == 1) {
            static_assert(Waves != 1 || Local <= 32);
            constexpr bool long_queue = Order == ExpertOrder::LongFirst;
            if (t < 32 && (long_queue || peak <= Rows)) {
                uint32_t before = 0, offset = 0;
                #pragma unroll
                for (int j = 0; j < Local; ++j) {
                    const uint32_t n = __shfl_sync(0xffffffffu, rows, j);
                    if ((long_queue ? n > rows : n < rows) || (n == rows && j < t)) {
                        before += n;
                        offset += long_queue ? (n + Rows - 1) / Rows : uint32_t(n != 0);
                    }
                }
                if (t < Local) {
                    cursor[t] = before + rows;
                    base[t] = offset;
                }
            }
        }
    }
    if constexpr (Waves == 1) {
        if (t < 32)
            __syncwarp();
    } else {
        __syncthreads();
    }
    auto extra = [&](int field) {
        if constexpr (Waves == 2)
            return wave_sums[1][field];
        return 0u;
    };
    auto sum = [&](int field) { return wave_sums[0][field] + extra(field); };
    const uint32_t global_peak = max(wave_sums[0][2], extra(2));
    if (t == 0) {
        isa::store_bypass(&q.total, sum(0));
        isa::store_bypass(&q.tiles, sum(1));
        isa::store_bypass(&q.active, sum(3));
        isa::store_bypass(&q.peak, global_peak);
        isa::store_bypass(&q.shallow, wave_sums[0][4] | extra(4));
    }
    if (t < Local) {
        const int rows = count[t];
        uint32_t tiles = base[t] + (t < 32 ? 0 : wave_sums[0][1]);
        uint32_t row_start = cursor[t] + (t < 32 ? 0 : wave_sums[0][0]) - rows;
        if constexpr (Order != ExpertOrder::Natural && Waves == 2) {
            static_assert(Waves != 2 || Local <= 64);
            constexpr bool long_queue = Order == ExpertOrder::LongFirst;
            if (long_queue || global_peak <= Rows) {
                uint32_t before = 0, offset = 0;
                #pragma unroll 8
                for (int j = 0; j < Local; ++j) {
                    const uint32_t n = count[j];
                    if ((long_queue ? n > uint32_t(rows) : n < uint32_t(rows)) || (n == uint32_t(rows) && j < t)) {
                        before += n;
                        offset += long_queue ? (n + Rows - 1) / Rows : uint32_t(n != 0);
                    }
                }
                row_start = before;
                tiles = offset;
            }
        }
        starts[t] = row_start;
        cursor[t] = 0;
        base[t] = tiles;
        if (p.stats)
            p.stats[t] += rows;
        const int first = first_tile_rows<Rows>(rows, sum(1));
        for (int off = 0; off < rows; off += Rows) {
            const int idx = tiles + off / Rows;
            isa::store_bypass(&p.tiles[idx].expert, t);
            const int live = off ? min(Rows, rows - off + (Rows - first)) : min(first, rows);
            isa::store_bypass(&p.tiles[idx].rows, live);
            if (idx < p.options.ring_rows / Rows) {
                isa::store_bypass(p.tile_ready + idx, 0u);
                isa::store_bypass(p.options.retired + 2 * idx, 0u);
                isa::store_bypass(p.options.retired + 2 * idx + 1, 0u);
                for (int w = 0; w < MaskWords; ++w)
                    isa::store_bypass(p.finished_first + idx * MaskWords + w, 0u);
            }
        }
    }
    __syncthreads();
    const int tiles = sum(1);
    const int total = sum(0);
    const bool need_index = tiles > p.options.ring_rows / Rows ||
                            (!Groups && !light_pull<DispatchThreads>(tiles, total));
    auto scatter = [&](uint32_t entry, int row) {
        const int e = entry >> ReturnPeerShift;
        const int first = first_tile_rows<Rows>(count[e], tiles);
        const int dest = base[e] * Rows + row + (row >= first ? Rows - first : 0);
        const bool last = row + 1 == count[e] || row + 1 == first;
        if (need_index) {
            const uint64_t task = (uint64_t(encode_return_row(src, entry & ReturnSlotMask)) << 32) |
                                  (uint32_t(last) << 31) | uint32_t(dest);
            isa::store_bypass(p.route_index + starts[e] + row, task);
        }
        isa::store_bypass(p.return_rows + dest, encode_return_row(src, int(entry & ReturnSlotMask)));
    };
    uint32_t* const scat_bins = [&]() -> uint32_t* {
        if constexpr (PerWarpHist)
            return warp_cnt[src];
        else
            return cursor;
    }();
    #pragma unroll
    for (int c = 0; c < CacheEntries; ++c) {
        const int i = lane_in_team + c * Team;
        if (i < n)
            scatter(cached[c], atomicAdd(scat_bins + (cached[c] >> ReturnPeerShift), 1u));
    }
    for (int i = lane_in_team + CacheEntries * Team; i < n; i += Team) {
        const uint32_t entry = isa::load_bypass(in + i);
        scatter(entry, atomicAdd(scat_bins + (entry >> ReturnPeerShift), 1u));
    }
    isa::wait_stores();
    __syncthreads();
    if (t == 0)
        isa::store_bypass(&q.metadata, epoch);
}

// Each warp moves one E4M3 row (H bytes) and its scale(s).
template <int Rows>
__device__ __forceinline__ void pull_row(const Launch& p, int slot, int r, int block,
                                         int src, int j, bool compact) {
    const int lane = threadIdx.x % 32;
    const int dest = slot * Rows + r;
    const auto* peer = p.peers[src];
    const int token = j / TopK;
    constexpr int Vectors = H / 16;
    constexpr int Passes = (Vectors + 31) / 32;
    const auto* x = reinterpret_cast<const uint4*>(peer + p.x_offset) + int64_t(token) * Vectors;
    auto* out = reinterpret_cast<uint4*>(p.grouped_x) + int64_t(dest) * Vectors;
    const bool is_local = isa::first_lane(src) == p.rank;

    if constexpr (Blockwise) {
        constexpr int SBlocks = H / 128;
        const auto* sf = reinterpret_cast<const float*>(peer + p.sf_offset) + int64_t(token) * SBlocks;
        auto* out_sf = p.grouped_sf + int64_t(slot) * SBlocks * Rows + r;
        float svals[(SBlocks + 31) / 32];
        #pragma unroll
        for (int k = 0; k < (SBlocks + 31) / 32; ++k)
            if (k * 32 + lane < SBlocks)
                svals[k] = isa::load_bypass(sf + k * 32 + lane);
        #pragma unroll
        for (int b = 0; b < Passes; b += 4) {
            uint4 data[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (b + i < Passes && (b + i) * 32 + lane < Vectors)
                    data[i] = CompactDecode ? comm::load_peer(x + (b + i) * 32 + lane, is_local)
                                            : isa::load_bypass(x + (b + i) * 32 + lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (b + i < Passes && (b + i) * 32 + lane < Vectors) {
                    if constexpr (CompactDecode) isa::store_bulk(out + (b + i) * 32 + lane, data[i]);
                    else isa::store_bypass(out + (b + i) * 32 + lane, data[i]);
                }
        }
        #pragma unroll
        for (int k = 0; k < (SBlocks + 31) / 32; ++k)
            if (k * 32 + lane < SBlocks)
                isa::store_bypass(out_sf + int64_t(k * 32 + lane) * Rows, svals[k]);
        if (lane == 0 && !compact)
            isa::store_bypass(p.return_rows + block * Rows + r, encode_return_row(src, j));
    } else {
        const auto* sf = reinterpret_cast<const float*>(peer + p.sf_offset);
        const float scale = lane == 0 ? isa::load_bypass(sf + token) : 0.f;
        #pragma unroll
        for (int b = 0; b < Passes; b += 4) {
            uint4 data[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (b + i < Passes && (b + i) * 32 + lane < Vectors)
                    data[i] = CompactDecode ? comm::load_peer(x + (b + i) * 32 + lane, is_local)
                                            : isa::load_bypass(x + (b + i) * 32 + lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (b + i < Passes && (b + i) * 32 + lane < Vectors) {
                    if constexpr (CompactDecode) isa::store_bulk(out + (b + i) * 32 + lane, data[i]);
                    else isa::store_bypass(out + (b + i) * 32 + lane, data[i]);
                }
            // Overlap scale & return_row stores with the second half of the row transfer (sf_overlap).
            if (b == 0 && lane == 0) {
                isa::store_bypass(p.grouped_sf + dest, scale);
                if (!compact)
                    isa::store_bypass(p.return_rows + block * Rows + r, encode_return_row(src, j));
            }
        }
    }
}

template <bool Exclusive = false>
__device__ __forceinline__ void publish_pull(const Launch& p, const Queues& q, int slot,
                                             uint32_t credit, bool live) {
    if (p.options.placement && live && isa::load_bypass(&q.ready))
        atomicOr(p.options.placement + 20, 1u);
    if constexpr (Exclusive)
        isa::store_bypass(p.tile_ready + slot, credit);
    else
        atomicAdd(p.tile_ready + slot, credit);
}

// Single-exit while loop in pull_tiles avoids the LLVM -ppu-simt-branch=false CFG structurizer bug!
template <int Rows, int Threads, int Groups>
__device__ __forceinline__ void pull_tiles(const Launch& p, Queues& q, int tiles, int blocks) {
    static_assert(Groups > 0 && Groups <= Rows);
    constexpr int Warps = Threads / 32;
    constexpr bool CoalesceScales = Blockwise && (Threads == 512) && (Rows % (Warps * Groups) == 0);
    constexpr int SBlocks = H / 128;
    __shared__ int job;
    __shared__ __align__(16) float sf_tsm[CoalesceScales ? SBlocks : 1][CoalesceScales ? Warps : 1];
    const int warp = int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) % 32;
    const int total_tickets = tiles * Groups;

    int ticket = int(blockIdx.x);
    if constexpr (Groups > 1) {
        if (!threadIdx.x)
            job = int(atomicAdd(&q.pull, 1u));
        isa::sync_tsm();
        ticket = job;
    }

    while (ticket < total_tickets) {
        const int tile = ticket / Groups;
        const int group = ticket % Groups;
        const int rows = isa::load_bypass(&p.tiles[tile].rows);
        const int base0 = group * Warps;
        if (base0 < rows) {
            if constexpr (CoalesceScales) {
                constexpr int Vectors = H / 16;
                constexpr int Passes = (Vectors + 31) / 32;
                for (int base_row = base0; base_row < rows; base_row += Warps * Groups) {
                    const int row = base_row + warp;
                    if (row < rows) {
                        const uint32_t desc = isa::load_bypass(p.return_rows + tile * Rows + row);
                        const int src = desc >> ReturnPeerShift;
                        const int token = int(desc & ReturnSlotMask) / TopK;
                        const auto* peer = p.peers[src];
                        const bool is_local = isa::first_lane(src) == p.rank;
                        const auto* x = reinterpret_cast<const uint4*>(peer + p.x_offset) + int64_t(token) * Vectors;
                        auto* out = reinterpret_cast<uint4*>(p.grouped_x) + int64_t(tile * Rows + row) * Vectors;
                        const auto* sf = reinterpret_cast<const float*>(peer + p.sf_offset) + int64_t(token) * SBlocks;
                        float svals[(SBlocks + 31) / 32];
                        #pragma unroll
                        for (int k = 0; k < (SBlocks + 31) / 32; ++k)
                            if (k * 32 + lane < SBlocks)
                                svals[k] = isa::load_bypass(sf + k * 32 + lane);
                        #pragma unroll
                        for (int b = 0; b < Passes; b += 4) {
                            uint4 data[4];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                if (b + i < Passes && (b + i) * 32 + lane < Vectors)
                                    data[i] = comm::load_peer(x + (b + i) * 32 + lane, is_local);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                if (b + i < Passes && (b + i) * 32 + lane < Vectors)
                                    isa::store_bulk(out + (b + i) * 32 + lane, data[i]);
                        }
                        #pragma unroll
                        for (int k = 0; k < (SBlocks + 31) / 32; ++k)
                            if (k * 32 + lane < SBlocks)
                                sf_tsm[k * 32 + lane][warp] = svals[k];
                    } else {
                        #pragma unroll
                        for (int k = 0; k < (SBlocks + 31) / 32; ++k)
                            if (k * 32 + lane < SBlocks)
                                sf_tsm[k * 32 + lane][warp] = 0.f;
                    }
                    isa::sync_tsm();
                    // Write 16 contiguous floats (4 uint4) per SBlock into column-major grouped_sf.
                    for (int idx_s = int(threadIdx.x); idx_s < SBlocks * 4; idx_s += Threads) {
                        const int sb = idx_s >> 2;
                        const int q4 = idx_s & 3;
                        const uint4 v = reinterpret_cast<const uint4*>(sf_tsm[sb])[q4];
                        auto* out_sf = reinterpret_cast<uint4*>(
                            p.grouped_sf + int64_t(tile) * SBlocks * Rows + int64_t(sb) * Rows + base_row);
                        isa::store_bypass(out_sf + q4, v);
                    }
                    isa::sync_tsm();
                }
            } else {
                const int first = base0 + warp;
                for (int row = first; row < rows; row += Warps * Groups) {
                    const uint32_t desc = isa::load_bypass(p.return_rows + tile * Rows + row);
                    pull_row<Rows>(p, tile, row, tile, desc >> ReturnPeerShift, desc & ReturnSlotMask, true);
                }
            }
            isa::wait_stores();
            __syncthreads();
        } else {
            isa::sync_tsm();
        }
        int credit = Rows / Groups;
        if constexpr (Rows % Groups != 0)
            credit += group < Rows % Groups;
        if (!threadIdx.x) {
            publish_pull<Groups == 1>(p, q, tile, credit, base0 < rows);
            if constexpr (Groups > 1)
                job = int(atomicAdd(&q.pull, 1u));
        }
        if constexpr (Groups > 1) {
            isa::sync_tsm();
            ticket = job;
        } else {
            ticket += blocks;
        }
    }
}

template <int Height, int DispatchThreads = dispatch_threads<Height>, ExpertOrder Order = ExpertOrder::Natural>
__global__ __launch_bounds__(DispatchThreads, DispatchThreads == 512 ? ((Height >= 96 && CanOrderExperts) ? 4 : 3) : 1)
void dispatch(Launch p, int blocks) {
    constexpr int Rows = slot_rows<Height>;
    constexpr int Groups = DispatchThreads == 512 ? PullGroups<Height> : 0;
    trace_unit(p, 0);
    auto& q = queues(p);
    const bool compact = compact_routes_enabled(p);
    const uint32_t epoch = compact ? 0u : next_epoch(p);
    if (compact) {
        if constexpr (CompactDecode)
            compact_routes<Rows, DispatchThreads, Order, Groups>(p, q);
    } else {
        begin(p, q, epoch);
        publish_routes(p, q, epoch);
        snapshot<Rows>(p, q, epoch);
    }
    const int tiles = int(isa::load_bypass(&q.tiles));
    const int total = int(isa::load_bypass(&q.total));
    const int lane = threadIdx.x % 32;
    const int warp = (blockIdx.x * DispatchThreads + threadIdx.x) / 32;
    const int local = Experts / p.ranks;
    const int ring = p.options.ring_rows / Rows;
    if constexpr (CompactDecode && Height == 16 && DispatchThreads == 256) {
        if (int64_t(total) > int64_t(tiles) * Height)
            blocks = gridDim.x;
        if (int(blockIdx.x) >= blocks)
            return;
        if (compact && tiles <= ring && light_pull<DispatchThreads>(tiles, total)) {
            pull_tiles<Rows, DispatchThreads, 1>(p, q, tiles, blocks);
            return;
        }
    }
    if constexpr (CompactDecode && Groups != 0) {
        if (compact && tiles <= ring) {
            pull_tiles<Rows, DispatchThreads, Groups>(p, q, tiles, blocks);
            return;
        }
    }
    const auto* ends = expert_ends(p);
    int e = 0;
    for (int step = 0;; ++step) {
        int i = warp + step * blocks * (DispatchThreads / 32);
        if (Order != ExpertOrder::Natural || tiles > ring) {
            const unsigned ticket = lane == 0 ? atomicAdd(&q.pull, 1u) : 0u;
            i = int(__shfl_sync(0xffffffffu, ticket, 0));
        }
        if (i >= total)
            break;
        int src, j, block, r;
        bool last;
        if (compact) {
            const uint64_t task = isa::load_bypass(p.route_index + i);
            const int offset = int(task & 0x7fffffffu);
            block = offset / Rows;
            r = offset % Rows;
            src = task >> (32 + ReturnPeerShift);
            j = uint32_t(task >> 32) & ReturnSlotMask;
            last = uint32_t(task) >> 31;
        } else {
            while (i >= int(isa::load_bypass(ends + e)))
                ++e;
            const int row = i - (e ? int(isa::load_bypass(ends + e - 1)) : 0);
            block = isa::load_bypass(ends + local + e) + row / Rows;
            r = row % Rows;
            src = 0;
            const int lo = e * p.ranks;
            while (row >= int(isa::load_bypass(p.route_counts + lo + src)))
                ++src;
            const uint32_t pos = isa::load_bypass(p.route_counts + Experts + lo + src) + uint32_t(row);
            j = isa::load_bypass(route_bank(p, p.rank, src, epoch) + 2 * local + pos);
            last = i + 1 == int(isa::load_bypass(ends + e));
        }
        const int slot = block % ring;
        const int gen = block / ring;
        if (gen && lane == 0)
            wait_for(p.options.retired + 2 * slot, gen * (2 * I / tile_n<Height>));
        __syncwarp();
        pull_row<Rows>(p, slot, r, block, src, j, compact);
        isa::wait_stores();
        __syncwarp();
        if (!lane)
            publish_pull(p, q, slot, last ? Rows - r : 1u, true);
    }
}

// ============================================================================
// Routed & Shared Tile Geometries
// ============================================================================

template <int Rows>
struct TileGeometry {
    static constexpr bool Tall160 = !Blockwise && Rows == 128 && CanOrderExperts;
    static constexpr bool Tall256N128 = !Blockwise && Rows == 192 && CanOrderExperts;
    static constexpr int TileMVal = slot_rows<Rows>;
    static constexpr int N = tile_n<Rows>;
    static constexpr int Stages = (N == 512 || Rows == 48) ? 3 : 4;
    static constexpr int Panels = Blockwise
        ? (Rows == 16 ? 1 : (Rows == 48 || Rows == 96) ? 3 : (Rows >= 128 ? 4 : 2))
        : (Rows == 16 ? 1 :
           Rows == 32 ? 2 :
           Rows == 48 ? 3 :
           Rows == 64 ? 2 :
           Rows == 96 ? 3 :
           Tall160 ? 5 :
           Rows == 128 ? 4 :
           Tall256N128 ? 4 : 3);
    // Gate & Down use identical thread counts; size Bytes for the full receive slot (TileMVal).
    static constexpr int ProjectM = (Rows == 16) ? 16 : TileMVal;
    static constexpr int PacketWidth = Tall256N128 ? 512 :
                                       (Blockwise && Panels == 4) ? 256 :
                                       ((N >= 256 && ProjectM >= 32) ? 64 : 0);
    using Gate = std::conditional_t<
        Blockwise,
        std::conditional_t<Panels == 4,
            mma::FP8BlockwiseHalfNProject<ProjectM, N, H, Panels, true, PacketWidth>,
            mma::FP8BlockwiseProject<ProjectM, N, H, Stages, Panels, true, false, PacketWidth, true>>,
        mma::FP8Project<ProjectM, N, H, Stages, Panels, PacketWidth>>;
    using Down = std::conditional_t<
        Blockwise,
        std::conditional_t<Panels == 4,
            mma::FP8BlockwiseHalfNProject<ProjectM, N, I, Panels, false, PacketWidth>,
            mma::FP8BlockwiseProject<ProjectM, N, I, Stages, Panels, false, false, PacketWidth, true>>,
        mma::FP8Project<ProjectM, N, I, Stages, Panels, PacketWidth>>;
    static constexpr int Threads = Gate::Threads;
    static constexpr int SlotStageBytes =
        (TileMVal * 64 + Gate::NWarps * 2 * Gate::BWords * int(sizeof(uint4)) +
         (Blockwise ? TileMVal * int(sizeof(float)) : 0) + 127) / 128 * 128;
    static constexpr int Bytes = std::max(std::max(Gate::ScratchBytes, Down::ScratchBytes), SlotStageBytes * Stages);
};

// PTPC Shared Expert geometries (DenseProject, identical to W4A4 proven set).
template <int Height, int Width, int Panels, int Stages, int Unroll, bool Cached = false, int OverrideWidth = 0>
struct SharedGeometry {
    static constexpr bool IsBlockwise = false;
    static constexpr int M = Height;
    static constexpr int N = Width;
    static constexpr int Cycles = Unroll;
    static constexpr bool CachedWeights = Cached;
    static constexpr int PacketWidth = OverrideWidth ? OverrideWidth :
                                       (N == 128 && Panels == 4)
                                           ? (Height == 64 ? 512 : Height == 256 ? 64 : 64)
                                           : (N == 256 && Height >= 128 && Panels == 4 ? 64 : 0);
    using SharedGate = mma::DenseProject<M, N, H, Stages, Panels, PacketWidth>;
    using SharedDown = mma::DenseProject<M, N, I, Stages, Panels, PacketWidth>;
    static constexpr int Threads = SharedGate::Threads;
    static constexpr int Bytes = std::max(SharedGate::ScratchBytes, SharedDown::ScratchBytes);
};

// Blockwise Shared Expert geometries (N=256 so W1 fuses SwiGLU + 1x128 FP8 quant!).
template <int Height, int Panels, int Stages, bool Cached = false, int OverrideWidth = 0>
struct BWSharedGeometry {
    static constexpr bool IsBlockwise = true;
    static constexpr int M = Height;
    static constexpr int N = 256;
    static constexpr int Cycles = 1;
    static constexpr bool CachedWeights = Cached;
    static constexpr int PacketWidth = OverrideWidth ? OverrideWidth : (Height >= 64 ? 64 : 0);
    using SharedGate = std::conditional_t<
        Panels == 4,
        mma::FP8BlockwiseHalfNProject<M, N, H, Panels, true, PacketWidth, true, true>,
        mma::FP8BlockwiseProject<M, N, H, Stages, Panels, true, true, PacketWidth, false>>;
    using SharedDown = std::conditional_t<
        Panels == 4,
        mma::FP8BlockwiseHalfNProject<M, N, I, Panels, false, PacketWidth, false, true>,
        mma::FP8BlockwiseProject<M, N, I, Stages, Panels, false, false, PacketWidth, false>>;
    static constexpr int Threads = SharedGate::Threads;
    static constexpr int Bytes = std::max(SharedGate::ScratchBytes, SharedDown::ScratchBytes);
};

using ShortShared = SharedGeometry<64, 256, 2, 3, 1>;
using WideShared32 = SharedGeometry<32, 128, 1, 4, 1>;
using WideShared64 = SharedGeometry<64, 128, 1, 4, 1>;
using WideShared128 = SharedGeometry<128, 128, 2, 4, 1>;
using TallShared = SharedGeometry<192, 128, 4, 3, 1>;
using PairedShared = SharedGeometry<256, 128, 4, 4, 2>;
using CachedPairedShared = SharedGeometry<256, 128, 4, 4, 2, true, 256>;

using BWShared32 = BWSharedGeometry<32, 2, 4, false>;
using BWShared64 = BWSharedGeometry<64, 2, 4, false>;
using BWCachedShared64 = BWSharedGeometry<64, 2, 4, true, 256>;
using BWCachedShared128 = BWSharedGeometry<128, 4, 4, true, 256>;

template <int Rows>
using SharedPlan = std::conditional_t<
    SharedBlockwise,
    std::conditional_t<Rows <= 48, BWShared32, BWShared64>,
    std::conditional_t<Rows == 16, SharedGeometry<32, 128, 2, 4, 1>,
    std::conditional_t<Rows == 32 || Rows == 48, SharedGeometry<128, 128, 4, 3, 1>,
    std::conditional_t<Rows == 64, ShortShared,
    std::conditional_t<Rows == 192 && CanOrderExperts, PairedShared,
                                   SharedGeometry<128, 256, 4, 4, 2>>>>>>;

// ============================================================================
// Routed Tile Execution (PTPC & Blockwise)
// ============================================================================

template <int Height, bool First, int ProjectRows = TileGeometry<Height>::ProjectM>
__device__ __forceinline__ void project_tile(const Launch& p, int idx, int col, uint8_t* memory, int rows) {
    using G = TileGeometry<Height>;
    constexpr int Rows = slot_rows<Height>;
    constexpr int N = G::N;
    constexpr int K = First ? H : I;
    constexpr int Columns = (First ? 2 * I : H) / N;
    constexpr int MWarps = G::Gate::MWarps;
    constexpr int Panels = ProjectRows / (16 * MWarps);
    static_assert(ProjectRows % (16 * MWarps) == 0 && Panels >= 1);
    const int ring = p.options.ring_rows / Rows;
    const int expert = isa::first_lane(isa::load_bypass(&p.tiles[idx].expert));
    const int slot = idx % ring;
    const int gen = idx / ring;
    const int base = slot * Rows;
    const int return_base = idx * Rows;
    const int64_t packet = (int64_t(expert) * Columns + col) * G::Gate::NWarps;
    const auto* a = (First ? p.grouped_x : p.mid) + int64_t(base) * K;
    const auto* b = (First ? p.w1 : p.w2) + packet * (K / 32) * G::Gate::BWords;

    // On ring wraparound (gen > 0), invalidate stale CE-L2 lines before reading reused slot.
    if (gen) {
        if (!threadIdx.x) {
            if constexpr (First) {
                wait_for(p.tile_ready + slot, uint32_t((gen + 1) * Rows));
            } else {
                const uint32_t expected = uint32_t(gen) * (H / G::N);
                while (isa::load_bypass(p.options.retired + 2 * slot + 1) < expected)
                    isa::pause();
                (void)isa::acquire_device(p.options.retired + 2 * slot + 1);
            }
        }
        __syncthreads();
    }

    if constexpr (Blockwise) {
        using P = std::conditional_t<
            Panels == 4,
            mma::FP8BlockwiseHalfNProject<ProjectRows, N, K, Panels, First, G::PacketWidth>,
            mma::FP8BlockwiseProject<ProjectRows, N, K, G::Stages, Panels, First, false,
                                     (G::ProjectM >= 32 ? 64 : 0), true>>;
        static_assert(P::Threads == G::Threads && P::ScratchBytes <= G::Bytes);
        constexpr int KBlocks = K / 128;
        const int warp_n = (threadIdx.x / 32) / P::MWarps;
        const float* sa = (First ? p.grouped_sf : p.mid_sf) + int64_t(slot) * KBlocks * Rows;
        const float* sb_gate = First
            ? (p.w1_sf + (int64_t(expert) * (2 * I / 128) + col) * KBlocks)
            : (p.w2_sf + (int64_t(expert) * (H / 128) + (col * P::NWarps + warp_n) / 2) * KBlocks);
        const float* sb_up = First ? (sb_gate + int64_t(I / 128) * KBlocks) : nullptr;
        const uint32_t* ready = First ? (p.tile_ready + slot) : (p.finished_first + slot * MaskWords);
        const uint32_t ready_target = First ? uint32_t((gen + 1) * Rows) : uint32_t(gen);
        constexpr int WaitCols = First ? 0 : (I / 128);
        auto result = P::template run<true, First ? 1 : 2, WaitCols, false>(
            a, sa, Rows, b, sb_gate, sb_up, rows,
            reinterpret_cast<typename P::Stage*>(memory), ready, ready_target);
        if constexpr (First) {
            if (gen) {
                if (!threadIdx.x)
                    wait_for(p.options.retired + 2 * slot + 1, gen * (H / G::N));
                __syncthreads();
            }
            activate_blockwise_staged<Rows, ProjectRows, N, P>(p, result, rows, slot, col, memory);
        } else {
            if constexpr (P::ScratchBytes >= ProjectRows * N * int(sizeof(bf16))) {
                routed_staged_store<ProjectRows, N, P, true>(p, result, rows, return_base, col, memory);
            } else {
                const int warp = threadIdx.x / 32;
                const int column = col * P::NWarps + warp / P::MWarps;
                const int panel = (warp % P::MWarps) * 16 * Panels;
                routed_store<Panels>(p, result.block, rows, return_base, column, threadIdx.x % 32, panel);
            }
        }
    } else {
        using P = mma::FP8Project<ProjectRows, N, K, G::Stages, Panels, G::PacketWidth>;
        static_assert(P::Threads == G::Threads && P::ScratchBytes <= G::Bytes);
        const uint32_t* ready = (First ? p.tile_ready : p.finished_first) + slot;
        const uint32_t ready_target = First ? uint32_t((gen + 1) * Rows) : uint32_t(gen + 1);
        auto result = P::template run<true, 1, true, false>(
            a, b, rows, reinterpret_cast<typename P::Stage*>(memory), ready, ready_target);
        if constexpr (First) {
            if (gen) {
                if (!threadIdx.x)
                    wait_for(p.options.retired + 2 * slot + 1, gen * (H / G::N));
                __syncthreads();
            }
            store_gate_ptpc<P>(p, result, expert, rows, base, col);
        } else {
            if constexpr ((N >= 256 || ProjectRows >= 128) && P::ScratchBytes >= ProjectRows * N * int(sizeof(bf16))) {
                routed_staged_store<ProjectRows, N, P, true, true>(p, result, rows, return_base, col, memory, expert, base);
            } else {
                scale_down_ptpc<P>(p, result, expert, rows, base, col);
                const int warp = threadIdx.x / 32;
                const int column = col * P::NWarps + warp / P::MWarps;
                const int panel = (warp % P::MWarps) * 16 * Panels;
                routed_store<Panels>(p, result.block, rows, return_base, column, threadIdx.x % 32, panel);
            }
        }
    }
}

template <int Height, bool First>
__device__ __forceinline__ void project_live_rows(const Launch& p, int idx, int col, uint8_t* memory) {
    using G = TileGeometry<Height>;
    const int rows = isa::load_bypass(&p.tiles[idx].rows);
    if constexpr (Height == 16) {
        if constexpr (slot_rows<16> == 16) {
            project_tile<Height, First, 16>(p, idx, col, memory, rows);
        } else if constexpr (slot_rows<16> == 32) {
            if (rows <= 16) project_tile<Height, First, 16>(p, idx, col, memory, rows);
            else project_tile<Height, First, 32>(p, idx, col, memory, rows);
        } else if constexpr (slot_rows<16> == 48) {
            if (rows <= 16) project_tile<Height, First, 16>(p, idx, col, memory, rows);
            else if (rows <= 32) project_tile<Height, First, 32>(p, idx, col, memory, rows);
            else project_tile<Height, First, 48>(p, idx, col, memory, rows);
        } else {
            if (rows <= 16) project_tile<Height, First, 16>(p, idx, col, memory, rows);
            else if (rows <= 32) project_tile<Height, First, 32>(p, idx, col, memory, rows);
            else if (rows <= 48) project_tile<Height, First, 48>(p, idx, col, memory, rows);
            else project_tile<Height, First, 64>(p, idx, col, memory, rows);
        }
    } else if constexpr (G::Tall256N128) {
        if (rows <= 64)
            project_tile<Height, First, 64>(p, idx, col, memory, rows);
        else if (rows <= 128)
            project_tile<Height, First, 128>(p, idx, col, memory, rows);
        else if (rows <= 192)
            project_tile<Height, First, 192>(p, idx, col, memory, rows);
        else
            project_tile<Height, First, 256>(p, idx, col, memory, rows);
    } else if constexpr (G::Tall160) {
        if (rows <= 64)
            project_tile<Height, First, 64>(p, idx, col, memory, rows);
        else if (rows <= 96)
            project_tile<Height, First, 96>(p, idx, col, memory, rows);
        else if (rows <= 128)
            project_tile<Height, First, 128>(p, idx, col, memory, rows);
        else
            project_tile<Height, First, 160>(p, idx, col, memory, rows);
    } else if constexpr (Height == 128 || (Height == 192 && Blockwise)) {
        if constexpr (Blockwise) {
            if (rows <= 32)
                project_tile<Height, First, 32>(p, idx, col, memory, rows);
            else if (rows <= 64)
                project_tile<Height, First, 64>(p, idx, col, memory, rows);
            else if (rows <= 96)
                project_tile<Height, First, 96>(p, idx, col, memory, rows);
            else
                project_tile<Height, First, 128>(p, idx, col, memory, rows);
        } else {
            if (rows <= 64)
                project_tile<Height, First, 64>(p, idx, col, memory, rows);
            else if (rows <= 96)
                project_tile<Height, First, 96>(p, idx, col, memory, rows);
            else
                project_tile<Height, First, 128>(p, idx, col, memory, rows);
        }
    } else if constexpr (Height == 96) {
        if constexpr (Blockwise) {
            if (rows <= 32)
                project_tile<Height, First, 32>(p, idx, col, memory, rows);
            else if (rows <= 64)
                project_tile<Height, First, 64>(p, idx, col, memory, rows);
            else
                project_tile<Height, First, 96>(p, idx, col, memory, rows);
        } else {
            if (rows <= 64)
                project_tile<Height, First, 64>(p, idx, col, memory, rows);
            else
                project_tile<Height, First, 96>(p, idx, col, memory, rows);
        }
    } else if constexpr (Height == 64) {
        if (rows <= 32)
            project_tile<Height, First, 32>(p, idx, col, memory, rows);
        else
            project_tile<Height, First, 64>(p, idx, col, memory, rows);
    } else if constexpr (Height == 48) {
        if (rows <= 16)
            project_tile<Height, First, 16>(p, idx, col, memory, rows);
        else if (rows <= 32)
            project_tile<Height, First, 32>(p, idx, col, memory, rows);
        else
            project_tile<Height, First, 48>(p, idx, col, memory, rows);
    } else if constexpr (Height == 32) {
        if (rows <= 16)
            project_tile<Height, First, 16>(p, idx, col, memory, rows);
        else
            project_tile<Height, First, 32>(p, idx, col, memory, rows);
    } else {
        project_tile<Height, First, slot_rows<Height>>(p, idx, col, memory, rows);
    }
}

// ============================================================================
// Compute Queue & Shared Kernel
// ============================================================================

template <typename G>
constexpr int shared_columns = std::max(std::max(2 * I, H) / G::N,
                                        (G::M + G::Threads / 32 - 1) / (G::Threads / 32));

template <int Height, bool Assist, bool OrderExperts, bool SkipPack = false>
__device__ __forceinline__ void compute_queue(const Launch& p, int workers);

template <typename G, int RefillRows = 0, bool RefillOrder = false>
__global__ void shared_kernel(Launch p, int teams, int workers = 0) {
    constexpr int Gates = 2 * I / G::N, Down = H / G::N;
    constexpr int Warps = G::Threads / 32;
    constexpr bool Coalesce = true;
    constexpr bool StageStore = true;
    extern __shared__ __align__(128) uint8_t memory[];
    trace_unit(p, 3);
    auto& q = queues(p);
    if (!threadIdx.x)
        (void)isa::acquire_device(q.se_quant_done);
    const int team = int(blockIdx.x) % teams;
    const int column = int(blockIdx.x) / teams;
    const int width = int(gridDim.x) / teams;
    const int tiles = (p.tokens + G::M - 1) / G::M;
    const int count = (tiles - team + teams - 1) / teams;
    constexpr bool NMajor = G::CachedWeights;
    constexpr bool RtW = !G::CachedWeights;

    if constexpr (G::IsBlockwise) {
        // Blockwise SE fuses SwiGLU + 1x128 FP8 quant into W1 -> ZERO quantize phase!
        if constexpr (NMajor) {
            for (int col = column; col < Gates; col += width) {
                for (int m = 0; m < count; ++m) {
                    run_shared_tile_blockwise<true, G::M, typename G::SharedGate, RtW>(
                        p, team + m * teams, col, memory);
                    isa::sync_tsm();
                }
            }
            if (column < Gates) {
                isa::wait_stores();
                __syncthreads();
                if (!threadIdx.x)
                    atomicAdd(q.se_gate_done + team, 1u);
            }
        } else {
            for (int j = column; j < count * Gates; j += width) {
                run_shared_tile_blockwise<true, G::M, typename G::SharedGate, RtW>(
                    p, team + (j / Gates) * teams, j % Gates, memory);
                isa::wait_stores();
                __syncthreads();
            }
            if (column < count * Gates && !threadIdx.x)
                atomicAdd(q.se_gate_done + team, 1u);
        }
        const int gate_workers = NMajor ? min(width, Gates) : min(width, count * Gates);
        if constexpr (NMajor) {
            for (int col = column; col < Down; col += width) {
                for (int m = 0; m < count; ++m) {
                    run_shared_tile_blockwise<false, G::M, typename G::SharedDown, RtW>(
                        p, team + m * teams, col, memory, q.se_gate_done + team, gate_workers);
                    isa::sync_tsm();
                }
            }
        } else {
            for (int j = column; j < count * Down; j += width) {
                run_shared_tile_blockwise<false, G::M, typename G::SharedDown, RtW>(
                    p, team + (j / Down) * teams, j % Down, memory, q.se_gate_done + team, gate_workers);
                isa::sync_tsm();
            }
        }
    } else {
        if constexpr (NMajor) {
            for (int col = column; col < Gates; col += width) {
                for (int m = 0; m < count; ++m) {
                    run_shared_tile<true, G::M, typename G::SharedGate, G::Cycles, Coalesce, StageStore, RtW>(
                        p, team + m * teams, col, memory);
                    isa::sync_tsm();
                }
            }
            if (column < Gates) {
                isa::wait_stores();
                __syncthreads();
                if (!threadIdx.x)
                    atomicAdd(q.se_gate_done + team, 1u);
            }
        } else {
            for (int j = column; j < count * Gates; j += width) {
                run_shared_tile<true, G::M, typename G::SharedGate, G::Cycles, Coalesce, StageStore, RtW>(
                    p, team + (j / Gates) * teams, j % Gates, memory);
                isa::wait_stores();
                __syncthreads();
            }
            if (column < count * Gates && !threadIdx.x)
                atomicAdd(q.se_gate_done + team, 1u);
        }
        const int last = team + (count - 1) * teams;
        const int rows = (count - 1) * G::M + min(G::M, p.tokens - last * G::M);
        const int producers = min(width, (rows + Warps - 1) / Warps);
        const int gate_workers = NMajor ? min(width, Gates) : min(width, count * Gates);
        const int tail = (NMajor ? Gates : count * Gates) % width;
        const int producer = column >= tail ? column - tail : column + width - tail;
        if (producer < producers) {
            if (!threadIdx.x)
                mma::wait_tile<false>(q.se_gate_done + team, gate_workers);
            __syncthreads();
            for (int row = producer * Warps + threadIdx.x / 32; row < rows; row += producers * Warps) {
                const int tile = team + (row / G::M) * teams;
                quantize_shared_row(p, tile * G::M + row % G::M);
            }
            isa::wait_stores();
            __syncthreads();
            if (!threadIdx.x)
                atomicAdd(q.se_quant_done + team, 1u);
        }
        if constexpr (NMajor) {
            for (int col = column; col < Down; col += width) {
                for (int m = 0; m < count; ++m) {
                    run_shared_tile<false, G::M, typename G::SharedDown, 1, Coalesce, StageStore, RtW>(
                        p, team + m * teams, col, memory, q.se_quant_done + team, producers);
                    isa::sync_tsm();
                }
            }
        } else {
            for (int j = column; j < count * Down; j += width) {
                run_shared_tile<false, G::M, typename G::SharedDown, 1, Coalesce, StageStore, RtW>(
                    p, team + (j / Down) * teams, j % Down, memory, q.se_quant_done + team, producers);
                isa::sync_tsm();
            }
        }
    }
    if constexpr (RefillRows > 0) {
        compute_queue<RefillRows, false, RefillOrder, true>(p, workers);
    }
}

template <int Height, bool Assist, bool OrderExperts, bool SkipPack>
__device__ __forceinline__ void compute_queue(const Launch& p, int workers_arg) {
    const bool entry_acq = workers_arg < 0;
    const int workers = workers_arg & 0x7fffffff;
    constexpr int Rows = slot_rows<Height>;
    constexpr int L1 = 2 * I / tile_n<Height>, L2 = H / tile_n<Height>;
    extern __shared__ __align__(128) uint8_t memory[];
    __shared__ uint32_t ticket;
    __shared__ Schedule plan;
    __shared__ bool last_w1;
    auto& q = queues(p);
    trace_unit(p, Assist ? 4 : 1);
    if constexpr (CompactDecode && !Assist && !SkipPack) {
        if (p.input && compact_routes_enabled(p))
            prepare_input(p);
    }
    if (!threadIdx.x) {
        if constexpr (SkipPack) {
            if (entry_acq)
                (void)isa::acquire_device(&q.metadata);
            mma::wait_tile<false>(&q.metadata, next_epoch(p));
        } else {
            wait_for(&q.metadata, next_epoch(p));
        }
        plan = schedule<Height, OrderExperts>(p, q, workers);
    }
    __syncthreads();
    const int ring = p.options.ring_rows / Rows;
    const bool reuse = plan.tiles > ring;
    if ((Assist && reuse) || blockIdx.x >= uint32_t(plan.tiles) * L1)
        return;
    const uint32_t total = plan.tiles * (L1 + L2);
    const uint32_t w1_count = plan.tiles * L1;
    bool take_down = false;
    bool drained = false;
    const bool eager = Height == 16 && w1_count <= uint32_t(workers + L1);
    constexpr uint32_t down_mask = 3u;

    auto publish_bw = [&](int job) {
        if (!threadIdx.x) {
            const int idx = job / L1, col = job % L1;
            const int slot = idx % ring;
            const uint32_t bit = 1u << (col % 32);
            atomicAdd(p.finished_first + slot * MaskWords + col / 32,
                      (idx / ring) & 1 ? 0u - bit : bit);
            if (reuse || p.options.placement) {
                const uint32_t prior = atomicAdd(p.options.retired + 2 * slot, 1u);
                if (p.options.placement && (prior + 1) % L1 == 0)
                    atomicAdd(&q.ready, 1u);
            }
        }
    };

    int retired = -1;
    for (;;) {
        if (!threadIdx.x) {
            uint32_t n = atomicAdd(take_down ? &q.w2_ticket : &q.w1_ticket, 1u);
            if (!take_down && n >= w1_count) {
                n = atomicAdd(&q.w2_ticket, 1u);
                drained = take_down = true;
            }
            ticket = take_down ? w1_count + n : n;
            const bool eligible = !plan.columns_first && n + 1 >= uint32_t(plan.first) &&
                                  (reuse || (eager ? n + workers >= w1_count : (L1 > L2 || !(n & down_mask))));
            take_down = drained || (!take_down && eligible);
        }
        isa::sync_tsm();
        if constexpr (Blockwise) {
            if (retired >= 0)
                publish_bw(retired);
            retired = -1;
        }
        if (ticket >= total)
            break;
        if (ticket < w1_count) {
            const int job = int(ticket);
            const int idx = job / L1, col = job % L1;
            project_live_rows<Height, true>(p, idx, col, memory);
            isa::wait_stores();
            if constexpr (Blockwise) {
                if (eager) {
                    __syncthreads();
                    publish_bw(job);
                } else {
                    retired = job;
                }
            } else {
                // PTPC: all W1 columns write mid_act (BF16); the last W1 column quantizes mid_act -> mid (FP8) + mid_sf.
                __syncthreads();
                const int slot = idx % ring;
                const int gen = idx / ring;
                if (!threadIdx.x) {
                    const uint32_t prior = atomicAdd(p.options.retired + 2 * slot, 1u);
                    const bool is_last = (prior + 1) == uint32_t((gen + 1) * L1);
                    last_w1 = is_last;
                    if (is_last && p.options.placement)
                        atomicAdd(&q.ready, 1u);
                }
                __syncthreads();
                if (last_w1) {
                    const int rows = isa::load_bypass(&p.tiles[idx].rows);
                    constexpr int Warps = TileGeometry<Height>::Threads / 32;
                    for (int r = int(threadIdx.x) / 32; r < rows; r += Warps) {
                        const int row = slot * Rows + r;
                        quantize_row_ptpc<2, I>(p.mid_act + int64_t(row) * I,
                                                p.mid + int64_t(row) * I,
                                                p.mid_sf + row, p.options.fast_math);
                    }
                    isa::wait_stores();
                    __syncthreads();
                    if (!threadIdx.x)
                        isa::store_bypass(p.finished_first + slot, uint32_t(gen + 1));
                }
            }
        } else {
            const int job = int(ticket - w1_count);
            const int idx = plan.columns_first ? job % plan.tiles : job / L2;
            const int col = plan.columns_first ? job / plan.tiles : job % L2;
            project_live_rows<Height, false>(p, idx, col, memory);
            if (reuse) {
                __syncthreads();
                if (!threadIdx.x) {
                    const int slot = idx % ring;
                    atomicAdd(p.options.retired + 2 * slot + 1, 1u);
                }
            }
        }
    }
    isa::wait_stores();
    isa::wait_remote_stores();
    __syncwarp();
    if (threadIdx.x % 32 == 0)
        isa::fence_system_uncached();
}

template <int Height, bool Assist, bool OrderExperts, bool SkipPack = false>
__global__ void compute(Launch p, int workers) {
    compute_queue<Height, Assist, OrderExperts, SkipPack>(p, workers);
}

__global__ void pack_input_kernel(Launch p) {
    trace_unit(p, 1);
    auto* local = p.peers[p.rank];
    auto* counts = p.route_counts;
    const uint32_t total = pack_total_work(p);
    constexpr uint32_t Warps = 8;
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    constexpr uint32_t Passes = Blockwise ? 4 : 1;
    const uint32_t batch = Warps * Passes;
    const uint32_t total_batches = (total + batch - 1u) / batch;
    const uint32_t chunk = ((total_batches + gridDim.x - 1u) / gridDim.x) * batch;
    __shared__ uint32_t claim;
    if (!threadIdx.x)
        claim = atomicAdd(counts, chunk);
    isa::sync_tsm();
    const uint32_t first = claim;
    if (first >= total)
        return;
    const uint32_t end = min(total, first + chunk);
    if constexpr (Blockwise) {
        const auto* input = reinterpret_cast<const uint4*>(p.input);
        auto* x = reinterpret_cast<uint2*>(local + p.x_offset);
        auto* sf = reinterpret_cast<float*>(local + p.sf_offset);
        for (uint32_t base = first; base < end; base += batch) {
            const uint32_t s0 = base + warp * Passes;
            #pragma unroll
            for (uint32_t j = 0; j < Passes; ++j) {
                if (s0 + j < end)
                    pack_input_blockwise_stripe(input, x, sf, s0 + j);
            }
        }
    } else {
        auto* x = local + p.x_offset;
        auto* sf = reinterpret_cast<float*>(local + p.sf_offset);
        for (uint32_t row = first + warp; row < end; row += Warps) {
            const int64_t off = int64_t(row) * H;
            quantize_row_ptpc<1, H, true>(p.input + off, x + off, sf + row);
        }
    }
    const uint32_t completed = end - first;
    if (completed) {
        isa::wait_stores();
        __syncwarp();
        if (lane == 0)
            isa::fence_system_uncached();
        __syncthreads();
        if (!threadIdx.x)
            atomicAdd(counts + 1, completed);
    }
}

template <int Threads, bool FullToken = false, bool PrefetchShared = false>
__global__ void finalize(Launch p) {
    trace_unit(p, 2);
    auto& q = queues(p);
    const uint32_t epoch = isa::load_bypass(&q.metadata);
    const int lane = int(threadIdx.x) - (Threads - 32);
    if (lane >= 0) {
        const bool owner = lane == 0 && atomicExch(&q.start, 0u) == epoch;
        if (__ballot_sync(0xffffffffu, owner)) {
            if (p.input && compact_routes_enabled(p) && lane < 2)
                isa::store_bypass(p.route_counts + lane, 0u);
            if (p.shared_x && lane < 2) {
                isa::store_bypass(q.se_gate_done + lane, 0u);
                isa::store_bypass(q.se_quant_done + lane, 0u);
            }
            for (int peer = lane; peer < p.ranks; peer += 32)
                comm::publish_epoch(header(p, peer).outputs_ready + p.rank, epoch);
        }
    }
    combine_bulk_role<Threads, CompactDecode, FullToken, PrefetchShared>(p, epoch);
}

// ============================================================================
// Partitioning, Occupancy Calibration, and Role Launching
// ============================================================================

struct Partition {
    unsigned dispatch_mask, compute_mask;
    int dispatch_units, compute_units;
};

__global__ void probe_ce_units(uint32_t* mask) {
    if (!threadIdx.x) {
        const uint32_t u = isa::unit_id();
        if (u < 128)
            atomicOr(mask + u / 32, 1u << (u % 32));
        isa::pause();
    }
}

inline hggcError_t partition(Partition& out) {
    int device, raw, units;
    if (auto err = hggcGetDevice(&device); err != hggcSuccess)
        return err;
    if (auto err = hggcDeviceGetAttribute(&raw, hggcDevAttrDispatchMask, device); err != hggcSuccess)
        return err;
    if (auto err = hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device); err != hggcSuccess)
        return err;
    const unsigned cu = unsigned(raw) & 0xf0000000u;
    unsigned compute_ce = unsigned(raw) & 0x3ffffu;
    unsigned dispatch_ce = 0;
    if (SP_MOE_DISPATCH_CES < 1 || SP_MOE_DISPATCH_CES >= __builtin_popcount(compute_ce))
        return hggcErrorInvalidConfiguration;
    const int width = __builtin_popcount(cu);
    const int holes = width * __builtin_popcount(compute_ce) - units;
    unsigned hole_ce = 0;
    if (holes > 0 && holes < width) {
        uint32_t* dev_mask = nullptr;
        if (hggcMalloc(&dev_mask, 4 * sizeof(uint32_t)) == hggcSuccess) {
            uint32_t seen[4] = {};
            int partial_count = 0;
            bool probe_ok = true;
            for (unsigned rem = compute_ce; rem; ) {
                const unsigned bit = rem & -rem;
                rem ^= bit;
                if (hggcFuncSetAttribute(reinterpret_cast<const void*>(probe_ce_units),
                                         hggcFuncAttributeDispatchMask, int(cu | bit)) != hggcSuccess ||
                    hggcMemset(dev_mask, 0, 4 * sizeof(uint32_t)) != hggcSuccess) {
                    probe_ok = false;
                    break;
                }
                probe_ce_units<<<width * 16, 32>>>(dev_mask);
                uint32_t host_mask[4] = {};
                if (hggcGetLastError() != hggcSuccess ||
                    hggcMemcpy(host_mask, dev_mask, sizeof(host_mask), hggcMemcpyDeviceToHost) != hggcSuccess) {
                    probe_ok = false;
                    break;
                }
                int live = 0;
                for (int k = 0; k < 4; ++k) {
                    live += __builtin_popcount(host_mask[k]);
                    seen[k] |= host_mask[k];
                }
                if (live == width - holes) {
                    hole_ce = bit;
                    ++partial_count;
                } else if (live != width) {
                    probe_ok = false;
                    break;
                }
            }
            (void)hggcFree(dev_mask);
            int unique_total = 0;
            for (int k = 0; k < 4; ++k)
                unique_total += __builtin_popcount(seen[k]);
            if (!probe_ok || partial_count != 1 || unique_total != units)
                hole_ce = 0;
        }
        (void)hggcGetLastError();
    }
    for (int i = 0; i < SP_MOE_DISPATCH_CES; ++i) {
        const unsigned bit = (i == 0 && hole_ce) ? hole_ce : (compute_ce & -compute_ce);
        dispatch_ce |= bit;
        compute_ce ^= bit;
    }
    const int d = width * __builtin_popcount(dispatch_ce);
    const int c = width * __builtin_popcount(compute_ce);
    if (holes < 0 || d <= holes || c <= holes)
        return hggcErrorInvalidConfiguration;
    out = {cu | dispatch_ce, cu | compute_ce, d - holes, hole_ce ? c : (c - holes)};
    return hggcSuccess;
}

inline hggcError_t bind(const void* fn, unsigned mask) {
    return hggcFuncSetAttribute(fn, hggcFuncAttributeDispatchMask, int(mask));
}

constexpr int CompactDispatchBlocks = 8 * SP_MOE_DISPATCH_CES;

template <int Rows>
constexpr int GridIndex = Rows == 16 ? 0 : Rows == 32 ? 1 : Rows == 48 ? 2 :
                          Rows == 64 ? 3 : Rows == 96 ? 4 : Rows == 128 ? 5 : 6;

constexpr bool CanPairShared = !SharedBlockwise && CanOrderExperts && SP_MOE_DISPATCH_CES == 1;
template <int Rows>
constexpr bool UsePairedShared = CanPairShared && (Rows == 96 || Rows == 128);
template <int Rows>
constexpr bool UseTallShared = !SharedBlockwise && CanOrderExperts && (Rows == 96 || Rows == 128);

template <int Rows, typename Plan>
constexpr bool InlineRefill = (Rows >= 32 && Rows <= 192) &&
                              Plan::Threads == TileGeometry<Rows>::Threads;

template <int Rows>
inline hggcError_t configure(const Partition& part, FP8W8BlockBudget& budget) {
    using G = TileGeometry<Rows>;
    using S = SharedPlan<Rows>;
    auto configure_role = [&](const void* kernel, unsigned mask, int units,
                              int threads, int bytes, int& blocks) {
        if (auto err = bind(kernel, mask); err != hggcSuccess)
            return err;
        if (bytes > 48 * 1024)
            if (auto err = hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes);
                err != hggcSuccess)
                return err;
        int active = 0;
        if (auto err = hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, bytes);
            err != hggcSuccess)
            return err;
        const int limit = active * units;
        blocks = blocks ? std::min(blocks, limit) : limit;
        return active ? hggcSuccess : hggcErrorInvalidConfiguration;
    };
    budget = {};
    if (auto err = bind(reinterpret_cast<const void*>(dispatch<Rows>), part.dispatch_mask); err != hggcSuccess)
        return err;
    auto configure_queue = [&](auto order) {
        constexpr bool OrderExperts = decltype(order)::value;
        constexpr auto order_kind = OrderExperts ? ExpertOrder::LongFirst : ExpertOrder::Natural;
        if constexpr (CompactDecode && PullGroups<Rows> != 0) {
            auto pull = reinterpret_cast<const void*>(dispatch<Rows, 512, order_kind>);
            if (auto err = bind(pull, part.dispatch_mask); err != hggcSuccess)
                return err;
        }
        if constexpr (CompactDecode) {
            auto helper = reinterpret_cast<const void*>(compute<Rows, true, OrderExperts>);
            if (auto err = configure_role(helper, part.dispatch_mask, part.dispatch_units,
                                          G::Threads, G::Bytes, budget.helper); err != hggcSuccess)
                return err;
        }
        auto main = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts>);
        if (auto err = configure_role(main, part.compute_mask, part.compute_units, G::Threads, G::Bytes, budget.routed);
            err != hggcSuccess)
            return err;
        if constexpr (CompactDecode && Rows >= 96) {
            auto refill_k = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts, true>);
            if (auto err = configure_role(refill_k, part.compute_mask, part.compute_units, G::Threads, G::Bytes, budget.routed);
                err != hggcSuccess)
                return err;
        }
        return hggcSuccess;
    };
    if constexpr (Rows != 192 || !CanOrderExperts) {
        if (auto err = configure_queue(std::false_type{}); err != hggcSuccess)
            return err;
    }
    if constexpr (CanOrderExperts && Rows >= 96) {
        if (auto err = configure_queue(std::true_type{}); err != hggcSuccess)
            return err;
    }
    auto configure_shared = [&](auto shape) {
        using Plan = decltype(shape);
        constexpr bool Inline = InlineRefill<Rows, Plan>;
        constexpr int Bytes = Inline ? std::max(Plan::Bytes, G::Bytes) : Plan::Bytes;
        if constexpr (Inline && CanOrderExperts && Rows >= 96) {
            if (auto err = configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, Rows, true>),
                                          part.compute_mask, part.compute_units, Plan::Threads, Bytes, budget.shared);
                err != hggcSuccess)
                return err;
            if constexpr (Rows == 192)
                return hggcSuccess;
        }
        return configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, Inline ? Rows : 0, false>),
                              part.compute_mask, part.compute_units, Plan::Threads, Bytes, budget.shared);
    };
    if (auto err = configure_shared(S{}); err != hggcSuccess)
        return err;
    if constexpr (SharedBlockwise) {
        if constexpr (Rows >= 64) {
            if (auto err = configure_shared(BWShared32{}); err != hggcSuccess) return err;
            if (auto err = configure_shared(BWCachedShared64{}); err != hggcSuccess) return err;
            if (auto err = configure_shared(BWCachedShared128{}); err != hggcSuccess) return err;
        }
    } else {
        if constexpr (Rows == 32 || Rows == 48) {
            if (auto err = configure_shared(SharedPlan<16>{}); err != hggcSuccess) return err;
            if constexpr (Rows == 32)
                if (auto err = configure_shared(ShortShared{}); err != hggcSuccess) return err;
        }
        if constexpr (Rows == 64) {
            if (auto err = configure_shared(WideShared32{}); err != hggcSuccess) return err;
            if (auto err = configure_shared(SharedPlan<16>{}); err != hggcSuccess) return err;
        }
        if constexpr (Rows == 96 && CanOrderExperts) {
            if (auto err = configure_shared(WideShared64{}); err != hggcSuccess) return err;
            if (auto err = configure_shared(WideShared128{}); err != hggcSuccess) return err;
        }
        if constexpr (UsePairedShared<Rows>) {
            if (auto err = configure_shared(PairedShared{}); err != hggcSuccess) return err;
            if (auto err = configure_shared(CachedPairedShared{}); err != hggcSuccess) return err;
        }
        if constexpr (UseTallShared<Rows>) {
            if (auto err = configure_shared(TallShared{}); err != hggcSuccess) return err;
        }
        if constexpr (Rows == 192 && CanOrderExperts) {
            if (auto err = configure_shared(CachedPairedShared{}); err != hggcSuccess) return err;
        }
    }
    return hggcSuccess;
}

inline hggcError_t configure_all(FP8W8GridConfig& grids, int show) {
    Partition part{};
    if (auto err = partition(part); err != hggcSuccess)
        return err;
    grids.dispatch_units = part.dispatch_units;
    grids.compute_units = part.compute_units;
    if constexpr (CompactDecode) {
        if (auto err = bind(reinterpret_cast<const void*>(pack_input_kernel), part.compute_mask); err != hggcSuccess)
            return err;
    }
    if (auto err = configure<16>(part, grids.tiles[0]); err != hggcSuccess) return err;
    if (auto err = configure<32>(part, grids.tiles[1]); err != hggcSuccess) return err;
    if (auto err = configure<48>(part, grids.tiles[2]); err != hggcSuccess) return err;
    if (auto err = configure<64>(part, grids.tiles[3]); err != hggcSuccess) return err;
    if (auto err = configure<96>(part, grids.tiles[4]); err != hggcSuccess) return err;
    if (auto err = configure<128>(part, grids.tiles[5]); err != hggcSuccess) return err;
    if (auto err = configure<192>(part, grids.tiles[6]); err != hggcSuccess) return err;
    if (show) {
        std::printf("[SP MoE W8A8%s] dispatch=%08x compute=%08x dispatch_units=%d compute_units=%d\n",
                    Blockwise ? "-BW" : "-PTPC",
                    part.dispatch_mask, part.compute_mask, grids.dispatch_units, grids.compute_units);
        std::fflush(stdout);
    }
    return hggcSuccess;
}

template <int Rows, ExpertOrder Order = ExpertOrder::Natural, typename S = SharedPlan<Rows>>
inline hggcError_t launch_roles(const Launch& p, hggcStream_t stream, hggcStream_t side, hggcEvent_t start,
                                hggcEvent_t done) {
    using G = TileGeometry<Rows>;
    constexpr bool OrderExperts = Order != ExpertOrder::Natural;
    if (!side || side == stream || !start || !done)
        return hggcErrorInvalidConfiguration;
    const auto& budget = p.options.grids.tiles[GridIndex<Rows>];
    const bool has_se = p.shared_x && p.tokens > 0;
    const bool compact = compact_routes_enabled(p);
    int grid = has_se ? std::min(budget.routed, budget.shared) : budget.routed;
    const bool parallel_dispatch = compact && PullGroups<Rows> != 0;
    const int tiles = (p.tokens + S::M - 1) / S::M;
    const bool single = (!S::IsBlockwise && S::CachedWeights) ||
                        (SP_MOE_DISPATCH_CES == 1 && compact && Rows == 128 && S::M == 128 && tiles == 3);
    const int max_teams = S::IsBlockwise
                              ? ((S::CachedWeights || Rows >= 48) ? 2 : 1)
                              : (!single && (Rows > 64 || S::N == 256) ? 2 : 1);
    const int teams = has_se ? std::min(tiles, std::min(max_teams, grid - 1)) : 0;
    if (has_se && (!teams || !p.options.shared_stream || p.options.shared_stream == side ||
                   p.options.shared_stream == stream || !p.options.shared_done))
        return hggcErrorInvalidConfiguration;
    if (auto err = hggcEventRecord(start, stream); err != hggcSuccess)
        return err;
    if (auto err = hggcStreamWaitEvent(side, start, 0); err != hggcSuccess)
        return err;
    constexpr int gates = 2 * I / S::N;
    int width = shared_columns<S>;
    if constexpr (S::IsBlockwise) {
        width = std::max(gates, H / S::N);
    } else if constexpr (CompactDecode && S::M == PairedShared::M && InlineRefill<Rows, S>) {
        if (compact && teams > 0)
            width = (gates + teams - 1) / teams;
    } else if constexpr (CompactDecode && (Rows == 48 || Rows == 96 || Rows == 192) && InlineRefill<Rows, S>) {
        if (compact && teams == 1 && tiles == 1 && width > gates)
            width = gates;
    }
    const int dense = teams ? teams * std::min(width, (grid - 1) / teams) : 0;
    const int workers = grid - dense;
    if (parallel_dispatch) {
        const int pulls = (Rows >= 96 && CanOrderExperts)
                              ? 4 * p.options.grids.dispatch_units
                              : std::min(CompactDispatchBlocks, 3 * p.options.grids.dispatch_units);
        dispatch<Rows, 512, Order><<<pulls, 512, 0, stream>>>(p, pulls);
    } else {
        const int units = p.options.grids.dispatch_units;
        const int pulls = units;
        const int blocks = compact && Rows == 16 && CompactExperts <= 32 ? 4 * units : pulls;
        dispatch<Rows><<<blocks, dispatch_threads<Rows>, 0, stream>>>(p, pulls);
    }
    if (auto err = hggcGetLastError(); err != hggcSuccess)
        return err;
    const bool sep_pack = CompactDecode && p.input && compact && Rows >= 96 && p.tokens >= 64;
    int helper_blocks = 0;
    if constexpr (CompactDecode) {
        const int refill = (Rows < 96 && parallel_dispatch) ? CompactDispatchBlocks : 0;
        helper_blocks = std::max(budget.helper, refill);
    }
    auto launch_helper = [&]() -> hggcError_t {
        if constexpr (CompactDecode) {
            compute<Rows, true, OrderExperts><<<helper_blocks, G::Threads, G::Bytes, stream>>>(p, workers);
            return hggcGetLastError();
        }
        return hggcSuccess;
    };
    const bool early_helper = CompactDecode && Rows >= 96 && has_se;
    if (early_helper) {
        if (auto err = launch_helper(); err != hggcSuccess)
            return err;
    }
    if (has_se) {
        if (auto err = hggcStreamWaitEvent(p.options.shared_stream, start, 0); err != hggcSuccess)
            return err;
        if constexpr (InlineRefill<Rows, S>) {
            constexpr int Bytes = std::max(S::Bytes, G::Bytes);
            shared_kernel<S, Rows, OrderExperts><<<dense, S::Threads, Bytes, p.options.shared_stream>>>(
                p, teams, workers);
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
        } else {
            shared_kernel<S><<<dense, S::Threads, S::Bytes, p.options.shared_stream>>>(p, teams);
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
            constexpr bool skip_refill_pack = CompactDecode && Rows >= 96;
            const int refill_blocks = std::max(dense, budget.routed - workers);
            compute<Rows, false, OrderExperts, skip_refill_pack><<<refill_blocks, G::Threads, G::Bytes, p.options.shared_stream>>>(
                p, skip_refill_pack ? (workers | int(1u << 31)) : workers);
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
        }
        if (auto err = hggcEventRecord(p.options.shared_done, p.options.shared_stream); err != hggcSuccess)
            return err;
    }
    if constexpr (CompactDecode && Rows >= 96) {
        if (sep_pack) {
            const uint32_t work = Blockwise ? (uint32_t(p.tokens) * (H / 256)) : uint32_t(p.tokens);
            const int batches = int((work + (Blockwise ? 31u : 7u)) / (Blockwise ? 32u : 8u));
            const int cu = p.options.grids.compute_units;
            const int pblocks = std::min(batches, has_se ? 3 * cu : 4 * cu);
            pack_input_kernel<<<pblocks, 256, 0, side>>>(p);
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
            compute<Rows, false, OrderExperts, true><<<workers, G::Threads, G::Bytes, side>>>(p, workers | int(1u << 31));
        } else {
            compute<Rows, false, OrderExperts><<<workers, G::Threads, G::Bytes, side>>>(p, workers);
        }
    } else {
        compute<Rows, false, OrderExperts><<<workers, G::Threads, G::Bytes, side>>>(p, workers);
    }
    if (auto err = hggcGetLastError(); err != hggcSuccess)
        return err;
    if (!early_helper) {
        if (auto err = launch_helper(); err != hggcSuccess)
            return err;
    }
    if (p.options.show_occupancy) {
        std::printf("[SP MoE W8A8%s] tokens=%d M=%d routed=%d shared=%d helper=%d\n",
                    Blockwise ? "-BW" : "-PTPC", p.tokens, Rows, workers, dense, helper_blocks);
        std::fflush(stdout);
    }
    if (has_se)
        if (auto err = hggcStreamWaitEvent(stream, p.options.shared_done, 0); err != hggcSuccess)
            return err;
    if (auto err = hggcEventRecord(done, side); err != hggcSuccess)
        return err;
    if (auto err = hggcStreamWaitEvent(stream, done, 0); err != hggcSuccess)
        return err;
    // Unbound finalize across all 39 CUs: H=4096 uses finalize<256, true, true/false> (Passes=2, W4A8 M5.1 win!)
    if constexpr (CompactDecode && H % 2048 == 0) {
        if (p.tokens >= 40) {
            if (has_se)
                finalize<256, true, true><<<p.tokens, 256, 0, stream>>>(p);
            else
                finalize<256, true, false><<<p.tokens, 256, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 2560 == 0) {
        if (p.tokens > 256) {
            if (has_se)
                finalize<320, true, true><<<p.tokens, 320, 0, stream>>>(p);
            else
                finalize<320, true, false><<<p.tokens, 320, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 1280 == 0) {
        if (p.tokens >= 40) {
            if (has_se)
                finalize<160, true, true><<<p.tokens, 160, 0, stream>>>(p);
            else
                finalize<160, true, false><<<p.tokens, 160, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 1024 == 0) {
        if (p.tokens >= 40) {
            if (has_se) {
                finalize<128, true, true><<<p.tokens, 128, 0, stream>>>(p);
            } else {
                finalize<128, true, false><<<p.tokens, 128, 0, stream>>>(p);
            }
            return hggcGetLastError();
        }
    }
    const int blocks = CompactDecode ? std::max(1, p.tokens * (H / 1024)) : p.options.grids.compute_units * 4;
    finalize<128><<<blocks, 128, 0, stream>>>(p);
    return hggcGetLastError();
}

inline hggcError_t launch(const Launch& p, hggcStream_t stream, hggcStream_t side, hggcEvent_t start,
                          hggcEvent_t done) {
    if constexpr (SharedBlockwise) {
        switch (routed_rows(p)) {
            case 16: return launch_roles<16>(p, stream, side, start, done);
            case 32: return launch_roles<32>(p, stream, side, start, done);
            case 48:
                return launch_roles<48>(p, stream, side, start, done);
            case 64:
                if (p.shared_x && p.tokens > 0 && p.tokens <= 32)
                    return launch_roles<64, ExpertOrder::Natural, BWShared32>(p, stream, side, start, done);
                if (p.shared_x && p.tokens > 128)
                    return launch_roles<64, ExpertOrder::Natural, BWCachedShared128>(p, stream, side, start, done);
                if (p.shared_x && p.tokens > 64)
                    return launch_roles<64, ExpertOrder::Natural, BWCachedShared64>(p, stream, side, start, done);
                return launch_roles<64>(p, stream, side, start, done);
            case 96:
                if constexpr (CanOrderExperts) {
                    if (p.tokens > 0 && compact_routes_enabled(p)) {
                        if (p.shared_x && p.tokens <= 32)
                            return launch_roles<96, ExpertOrder::LongFirst, BWShared32>(p, stream, side, start, done);
                        if (p.shared_x && p.tokens > 128)
                            return launch_roles<96, ExpertOrder::LongFirst, BWCachedShared128>(p, stream, side, start, done);
                        if (p.shared_x && p.tokens > 64)
                            return launch_roles<96, ExpertOrder::LongFirst, BWCachedShared64>(p, stream, side, start, done);
                        return launch_roles<96, ExpertOrder::LongFirst>(p, stream, side, start, done);
                    }
                }
                return launch_roles<96>(p, stream, side, start, done);
            case 128:
                if constexpr (CanOrderExperts) {
                    if (p.tokens > 0 && compact_routes_enabled(p)) {
                        if (p.shared_x && p.tokens <= 32)
                            return launch_roles<128, ExpertOrder::LongFirst, BWShared32>(p, stream, side, start, done);
                        if (p.shared_x && p.tokens > 128)
                            return launch_roles<128, ExpertOrder::LongFirst, BWCachedShared128>(p, stream, side, start, done);
                        if (p.shared_x && p.tokens > 64)
                            return launch_roles<128, ExpertOrder::LongFirst, BWCachedShared64>(p, stream, side, start, done);
                        return launch_roles<128, ExpertOrder::LongFirst>(p, stream, side, start, done);
                    }
                }
                return launch_roles<128>(p, stream, side, start, done);
            default:
                if constexpr (CanOrderExperts) {
                    if (p.shared_x && p.tokens > 128)
                        return launch_roles<192, ExpertOrder::LongFirst, BWCachedShared128>(p, stream, side, start, done);
                    if (p.shared_x && p.tokens > 64)
                        return launch_roles<192, ExpertOrder::LongFirst, BWCachedShared64>(p, stream, side, start, done);
                    return launch_roles<192, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
                return launch_roles<192>(p, stream, side, start, done);
        }
    } else {
        switch (routed_rows(p)) {
            case 16: return launch_roles<16>(p, stream, side, start, done);
            case 32:
                if (p.shared_x && p.tokens > 0 && p.tokens <= SharedPlan<16>::M)
                    return launch_roles<32, ExpertOrder::Natural, SharedPlan<16>>(p, stream, side, start, done);
                if (p.shared_x && p.tokens > 0 && p.tokens <= ShortShared::M)
                    return launch_roles<32, ExpertOrder::Natural, ShortShared>(p, stream, side, start, done);
                return launch_roles<32>(p, stream, side, start, done);
            case 48:
                if (p.shared_x && p.tokens <= SharedPlan<16>::M)
                    return launch_roles<48, ExpertOrder::Natural, SharedPlan<16>>(p, stream, side, start, done);
                return launch_roles<48>(p, stream, side, start, done);
            case 64:
                if (p.shared_x && p.tokens > 0 && p.tokens <= WideShared32::M && compact_routes_enabled(p))
                    return launch_roles<64, ExpertOrder::Natural, WideShared32>(p, stream, side, start, done);
                if (p.shared_x && p.tokens <= SharedPlan<16>::M)
                    return launch_roles<64, ExpertOrder::Natural, SharedPlan<16>>(p, stream, side, start, done);
                return launch_roles<64>(p, stream, side, start, done);
            case 96:
                if constexpr (CanOrderExperts) {
                    if (p.tokens > 0 && compact_routes_enabled(p)) {
                        if (p.shared_x && p.tokens <= WideShared64::M)
                            return launch_roles<96, ExpertOrder::LongFirst, WideShared64>(p, stream, side, start, done);
                        if (p.shared_x && p.tokens <= WideShared128::M)
                            return launch_roles<96, ExpertOrder::LongFirst, WideShared128>(p, stream, side, start, done);
                        if constexpr (UseTallShared<96>) {
                            if (p.shared_x && p.tokens <= TallShared::M)
                                return launch_roles<96, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
                        }
                        if constexpr (UsePairedShared<96>) {
                            if (p.shared_x && p.tokens > TallShared::M) {
                                if (p.tokens <= PairedShared::M)
                                    return launch_roles<96, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                                return launch_roles<96, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                            }
                        }
                        return launch_roles<96, ExpertOrder::LongFirst>(p, stream, side, start, done);
                    }
                }
                return launch_roles<96>(p, stream, side, start, done);
            case 128:
                if constexpr (CanOrderExperts) {
                    if (p.tokens > 0 && compact_routes_enabled(p)) {
                        if (p.shared_x && p.tokens > SharedPlan<128>::M) {
                            if constexpr (UseTallShared<128>) {
                                if (p.tokens <= TallShared::M)
                                    return launch_roles<128, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
                            }
                            if constexpr (UsePairedShared<128>) {
                                if (p.tokens <= PairedShared::M)
                                    return launch_roles<128, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                                return launch_roles<128, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                            }
                        }
                        return launch_roles<128, ExpertOrder::LongFirst>(p, stream, side, start, done);
                    }
                }
                return launch_roles<128>(p, stream, side, start, done);
            default:
                if constexpr (CanOrderExperts) {
                    if (p.shared_x && p.tokens > 256)
                        return launch_roles<192, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                    return launch_roles<192, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
                return launch_roles<192>(p, stream, side, start, done);
        }
    }
}

}  // namespace sp_moe

extern "C" int sp_moe_configure_partition(sp_moe::FP8W8GridConfig* grids, int show_log) {
    return int(sp_moe::configure_all(*grids, show_log));
}

extern "C" int fp8_fp8_sp_moe(const sp_moe::Launch* request, hggcStream_t stream,
                              hggcStream_t side, hggcEvent_t start, hggcEvent_t done) {
    return sp_moe::launch(*request, stream, side, start, done);
}
