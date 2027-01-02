#pragma once

#include <sp_moe/comm/peer.cuh>
#include <sp_moe/layout/fp8_fp4_sp_moe.cuh>
#include <sp_moe/isa/warp.cuh>
#include <sp_moe/isa/convert.cuh>
#include <sp_moe/common/block_mma.cuh>

namespace sp_moe {

__device__ __forceinline__ float swiglu(float gate, float up, float limit) {
    gate = fminf(gate, limit);
    up = fmaxf(-limit, fminf(up, limit));
    return (gate * __ppu_sgmdf(gate)) * up;
}

// Only the PTPC shared expert consumes BF16 gates and rounds SiLU before multiplying by up.
__global__ void make_silu_table(float* table, uint32_t* units) {
    if (units && !threadIdx.x)
        units[blockIdx.x] = isa::unit_id();
    const uint32_t bits = blockIdx.x * blockDim.x + threadIdx.x;
    const float gate = __uint_as_float(bits << 16);
    table[bits] = isa::round_bf16(gate * (1.f / (1.f + expf(-gate))));
}

struct ReturnVectors {
    uint4 first, second;
};

__device__ __forceinline__ ReturnVectors pack_return_row(const mma::Accumulator (&acc)[4], int row_half) {
    uint32_t pairs[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int index = (j & 1) * 4 + 2 * row_half;
        pairs[j] = isa::bf16_pair(acc[j / 2].v[index], acc[j / 2].v[index + 1]);
    }
    return {{pairs[0], pairs[1], pairs[2], pairs[3]}, {pairs[4], pairs[5], pairs[6], pairs[7]}};
}

// W8A8 PTPC shared expert.
template <int MTiles, bool Coalesce = false>
__device__ __forceinline__ void shared_activation(const Launch& p, const mma::Accumulator (&acc)[MTiles][4],
                                                  int rows, int base, int column, int lane, int row_offset = 0) {
    const float clamp = isa::round_bf16(p.clamp);
    auto silu_bf16 = [](float g) {
        return (g < -88.5f) ? -0.f : isa::round_bf16(g * __ppu_sgmdf(g));
    };
    if constexpr (Coalesce) {
        if (row_offset >= rows)
            return;
        float2 w1g[2][2], w1u[2][2];
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int col_base = (2 * column + tile) * 16 + (lane % 4) * 2;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int col = col_base + half * 8;
                w1g[tile][half] = *reinterpret_cast<const float2*>(p.shared_w1_sf + col);
                w1u[tile][half] = *reinterpret_cast<const float2*>(p.shared_w1_sf + I + col);
            }
        }
        float scales[MTiles][2];
        #pragma unroll
        for (int m = 0; m < MTiles; ++m) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = row_offset + m * TileM + r * 8 + lane / 4;
                scales[m][r] = row < rows ? p.shared_x_sf[base + row] : 0.f;
            }
        }
        const int sub = lane & 3;
        #pragma unroll
        for (int m = 0; m < MTiles; ++m) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = row_offset + m * TileM + r * 8 + lane / 4;
                const bool live = row < rows;
                const float scale = scales[m][r];
                uint32_t ps[4];
                #pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int j0 = half * 4 + r * 2;
                        const float g0 = fminf(isa::round_bf16(acc[m][tile].v[j0] * scale * w1g[tile][half].x), clamp);
                        const float u0 = fmaxf(-clamp, fminf(isa::round_bf16(acc[m][tile + 2].v[j0] * scale * w1u[tile][half].x), clamp));
                        const float g1 = fminf(isa::round_bf16(acc[m][tile].v[j0 + 1] * scale * w1g[tile][half].y), clamp);
                        const float u1 = fmaxf(-clamp, fminf(isa::round_bf16(acc[m][tile + 2].v[j0 + 1] * scale * w1u[tile][half].y), clamp));
                        ps[tile * 2 + half] = isa::bf16_pair(silu_bf16(g0) * u0, silu_bf16(g1) * u1);
                    }
                }
                // 4x4 transpose across the four lanes sharing each row to emit coalesced uint4 stores.
                const uint32_t b0 = __shfl_xor_sync(0xffffffffu, (sub & 1) ? ps[0] : ps[1], 1, 4);
                const uint32_t t00 = (sub & 1) ? b0 : ps[0];
                const uint32_t t01 = (sub & 1) ? ps[1] : b0;
                const uint32_t b1 = __shfl_xor_sync(0xffffffffu, (sub & 1) ? ps[2] : ps[3], 1, 4);
                const uint32_t t10 = (sub & 1) ? b1 : ps[2];
                const uint32_t t11 = (sub & 1) ? ps[3] : b1;
                const uint32_t d0 = __shfl_xor_sync(0xffffffffu, (sub & 2) ? t00 : t10, 2, 4);
                const uint32_t d1 = __shfl_xor_sync(0xffffffffu, (sub & 2) ? t01 : t11, 2, 4);
                const uint4 out_v{(sub & 2) ? d0 : t00, (sub & 2) ? d1 : t01,
                                  (sub & 2) ? t10 : d0, (sub & 2) ? t11 : d1};
                if (live) {
                    auto* dst_u4 = reinterpret_cast<uint4*>(p.shared_act + int64_t(base + row) * I) + column * 4 + sub;
                    isa::store_bypass(dst_u4, out_v);
                }
            }
        }
        return;
    }
    #pragma unroll
    for (int m = 0; m < MTiles; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            if (row >= rows)
                continue;
            const float scale = p.shared_x_sf[base + row];
            auto* dst_row = reinterpret_cast<uint32_t*>(p.shared_act + int64_t(base + row) * I);
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const int col_base = (2 * column + tile) * 16 + (lane % 4) * 2;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int col = col_base + half * 8;
                    const int j0 = half * 4 + r * 2;
                    const float2 w1g = *reinterpret_cast<const float2*>(p.shared_w1_sf + col);
                    const float2 w1u = *reinterpret_cast<const float2*>(p.shared_w1_sf + I + col);
                    const float g0 = fminf(isa::round_bf16(acc[m][tile].v[j0] * scale * w1g.x), clamp);
                    const float u0 = fmaxf(-clamp, fminf(isa::round_bf16(acc[m][tile + 2].v[j0] * scale * w1u.x), clamp));
                    const float g1 = fminf(isa::round_bf16(acc[m][tile].v[j0 + 1] * scale * w1g.y), clamp);
                    const float u1 = fmaxf(-clamp, fminf(isa::round_bf16(acc[m][tile + 2].v[j0 + 1] * scale * w1u.y), clamp));
                    const uint32_t pair = isa::bf16_pair(silu_bf16(g0) * u0, silu_bf16(g1) * u1);
                    isa::store_bypass(dst_row + col / 2, pair);
                }
            }
        }
    }
}

template <int MTiles, bool Early>
__device__ __forceinline__ void routed_store(const Launch& p, const mma::Accumulator (&acc)[MTiles][4],
                                             int rows, int base, int column, int lane, int row_offset,
                                             uint32_t descriptor, uint64_t peer) {
    #pragma unroll
    for (int m = 0; m < MTiles; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            uint4* dst;
            if constexpr (Early) {
                // All lanes take part in the shuffles, including lanes beyond the live rows.
                const uint32_t desc = __shfl_sync(0xffffffffu, descriptor, row);
                const int owner = desc >> ReturnPeerShift;
                const uint64_t addr = __shfl_sync(0xffffffffu, peer, owner);
                dst = reinterpret_cast<uint4*>(addr) + int64_t(desc & ReturnSlotMask) * (H / 8);
            }
            if (row >= rows)
                continue;
            if constexpr (!Early)
                dst = return_row(p, base + row);
            auto* vector = dst + column * 8 + (lane % 4) * 2;
            const auto packed = pack_return_row(acc[m], r);
            isa::store_bypass(vector, packed.first);
            isa::store_bypass(vector + 1, packed.second);
        }
    }
}

template <int MTiles, bool Coalesce = false>
__device__ __forceinline__ void shared_store(const Launch& p, const mma::Accumulator (&acc)[MTiles][4],
                                             int rows, int base, int column, int lane, int row_offset = 0) {
    float2 w2sf[Coalesce ? 8 : 1];
    float scales[Coalesce ? MTiles : 1][2];
    if constexpr (Coalesce) {
        if (row_offset >= rows)
            return;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = column * 64 + j * 8 + (lane % 4) * 2;
            w2sf[j] = *reinterpret_cast<const float2*>(p.shared_w2_sf + col);
        }
        #pragma unroll
        for (int m = 0; m < MTiles; ++m) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = row_offset + m * TileM + lane / 4 + r * 8;
                scales[m][r] = row < rows ? isa::load_bypass(p.shared_mid_sf + base + row) : 0.f;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MTiles; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            if constexpr (!Coalesce) {
                if (row >= rows)
                    continue;
            }
            const float scale = Coalesce ? scales[m][r] : isa::load_bypass(p.shared_mid_sf + base + row);
            uint32_t pairs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int index = (j & 1) * 4 + 2 * r;
                const float2 sf = [&]() {
                    if constexpr (Coalesce)
                        return w2sf[j];
                    const int col = column * 64 + j * 8 + (lane % 4) * 2;
                    return *reinterpret_cast<const float2*>(p.shared_w2_sf + col);
                }();
                const float lo = acc[m][j / 2].v[index] * scale * sf.x;
                const float hi = acc[m][j / 2].v[index + 1] * scale * sf.y;
                pairs[j] = isa::bf16_pair(lo, hi);
            }
            if (!Coalesce || row < rows) {
                auto* dst = reinterpret_cast<uint4*>(p.shared_out);
                dst += int64_t(base + row) * (H / 8) + column * 8 + (lane % 4) * 2;
                const uint4 v0{pairs[0], pairs[1], pairs[2], pairs[3]};
                const uint4 v1{pairs[4], pairs[5], pairs[6], pairs[7]};
                isa::store_bypass(dst, v0);
                isa::store_bypass(dst + 1, v1);
            }
        }
    }
}

template <class Project>
__device__ __forceinline__ void shared_store_staged(const Launch& p, const typename Project::Result& acc,
                                                    int rows, int base, int task, uint8_t* memory) {
    constexpr int TileRows = Project::MWarps * Project::MPanels * TileM;
    constexpr int Vectors = Project::NWarps * 8;
    constexpr int StrideV = Vectors + 1;
    static_assert(Project::ScratchBytes >= TileRows * StrideV * int(sizeof(uint4)));
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int wn = warp / Project::MWarps;
    const int column = task + wn;
    const int row_offset = (warp % Project::MWarps) * TileM * Project::MPanels;
    float2 w2sf[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = column * 64 + j * 8 + (lane % 4) * 2;
        w2sf[j] = *reinterpret_cast<const float2*>(p.shared_w2_sf + col);
    }
    float scales[Project::MPanels][2];
    #pragma unroll
    for (int m = 0; m < Project::MPanels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            scales[m][r] = row < rows ? isa::load_bypass(p.shared_mid_sf + base + row) : 0.f;
        }
    }
    auto* stg = reinterpret_cast<uint4*>(memory);
    isa::sync_tsm();
    #pragma unroll
    for (int m = 0; m < Project::MPanels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            const float scale = scales[m][r];
            uint32_t pairs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int index = (j & 1) * 4 + 2 * r;
                const float lo = acc.block[m][j / 2].v[index] * scale * w2sf[j].x;
                const float hi = acc.block[m][j / 2].v[index + 1] * scale * w2sf[j].y;
                pairs[j] = isa::bf16_pair(lo, hi);
            }
            auto* dst_s = stg + row * StrideV + wn * 8 + (lane % 4) * 2;
            dst_s[0] = uint4{pairs[0], pairs[1], pairs[2], pairs[3]};
            dst_s[1] = uint4{pairs[4], pairs[5], pairs[6], pairs[7]};
        }
    }
    isa::sync_tsm();
    if constexpr (Vectors == 32) {
        constexpr int Warps = Project::Threads / 32;
        for (int r = warp; r < rows; r += Warps) {
            const uint4 v = isa::load_bulk_shared_b32x4(stg + r * StrideV, lane);
            isa::store_bulk(reinterpret_cast<uint4*>(p.shared_out) + int64_t(base + r) * (H / 8) + task * 8 + lane, v);
        }
    } else {
        static_assert(Vectors == 16);
        constexpr int Warps = Project::Threads / 32;
        const int scalar_rows = isa::first_lane(rows);
        for (int r = isa::first_lane(warp); r < scalar_rows; r += Warps) {
            const uint2 v = isa::load_bulk_shared_b32x2(stg + r * StrideV, lane);
            isa::store_bulk_b32x2(reinterpret_cast<uint2*>(p.shared_out + int64_t(base + r) * H + task * 64) + lane, v);
        }
    }
}

template <bool First, class Project, bool Coalesce = false, bool StageStore = Coalesce>
__device__ __forceinline__ void shared_epilogue(const Launch& p, const typename Project::Result& acc,
                                                int rows, int base, int task, uint8_t* memory = nullptr) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int logical_column = task + warp / Project::MWarps;
    const int row_offset = (warp % Project::MWarps) * TileM * Project::MPanels;
    if constexpr (First) {
        shared_activation<Project::MPanels, Coalesce>(p, acc.block, rows, base, logical_column, lane, row_offset);
    } else if constexpr (StageStore && (Project::MPanels >= 4 || (Project::MPanels == 2 && Project::MWarps >= 2)) &&
                         (Project::NWarps == 2 || Project::NWarps == 4) &&
                         Project::ScratchBytes >= Project::MWarps * Project::MPanels * TileM * (Project::NWarps * 8 + 1) * int(sizeof(uint4))) {
        shared_store_staged<Project>(p, acc, rows, base, task, memory);
    } else {
        shared_store<Project::MPanels, Coalesce>(p, acc.block, rows, base, logical_column, lane, row_offset);
    }
}

// The four lanes of each MMA row use the same scale. Load up to two
// M16 panels per warp instruction, clamping unused lanes on the tail.
template <int Panels>
struct RowScales {
    static constexpr int Groups = (Panels + 1) / 2;
    float values[Groups];

    __device__ __forceinline__ void load(const float* scales, float inv_scale, int rows,
                                          int row_base, int lane) {
        #pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int row = min(row_base + g * 32 + lane, rows - 1);
            values[g] = isa::load_bypass(scales + row) * inv_scale;
        }
    }

    __device__ __forceinline__ float get(int panel, int half, int lane) const {
        const int src = (panel % 2) * TileM + half * 8 + lane / 4;
        return __shfl_sync(0xffffffffu, values[panel / 2], src);
    }
};

// Each WarpN=32 warp owns one gate N16 panel and its matching up N16 panel
// (16 output channels). One xor-1 shuffle forms coalesced 8B uint2 stores.
template <class Project>
__device__ __forceinline__ void store_gate(const Launch& p, const typename Project::Result& acc,
                                           int rows, int base, int column,
                                           const RowScales<Project::MPanels>& scales) {
    constexpr int Panels = Project::MPanels;
    const float limit = isa::round_bf16(p.clamp);
    static_assert(Project::NPanels == 2);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int sub = lane & 3;
    const int row_base = (warp % Project::MWarps) * Panels * TileM;
    const int channel = (column * Project::NWarps + warp / Project::MWarps) * 16;
    const int sub_dst = (sub & 1) * 2 + (sub >> 1);
    #pragma unroll
    for (int m = 0; m < Panels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float scale = scales.get(m, r, lane);
            const auto& gate = acc.block[m][0].v;
            const auto& up = acc.block[m][1].v;
            uint32_t pairs[2];
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int idx = 2 * r + 4 * pair;
                auto activate = [&](int half) {
                    return swiglu(gate[idx + half] * scale, up[idx + half] * scale, limit);
                };
                pairs[pair] = isa::bf16_pair(activate(0), activate(1));
            }
            const uint32_t b = __shfl_xor_sync(0xffffffffu, (sub & 1) ? pairs[0] : pairs[1], 1, 4);
            const uint2 out_v{(sub & 1) ? b : pairs[0], (sub & 1) ? pairs[1] : b};
            const int row = row_base + m * TileM + lane / 4 + r * 8;
            if (row < rows) {
                auto* dst_u2 = reinterpret_cast<uint2*>(p.mid + int64_t(base + row) * (2 * I)) + channel / 4 + sub_dst;
                isa::store_bypass(dst_u2, out_v);
            }
        }
    }
}

template <class Project>
__device__ __forceinline__ void scale_down(typename Project::Result& acc,
                                            const RowScales<Project::MPanels>& scales) {
    const int lane = threadIdx.x % 32;
    constexpr int Panels = Project::MPanels;
    #pragma unroll
    for (int m = 0; m < Panels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float scale = scales.get(m, r, lane);
            #pragma unroll
            for (int n = 0; n < Project::NPanels; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc.block[m][n].v[2 * r + j % 2 + 4 * (j / 2)] *= scale;
            }
        }
    }
}

template <int Rows, int NTile, typename Project>
__device__ __forceinline__ void routed_staged_store(const Launch& p, const typename Project::Result& acc,
                                                    int live_rows, int column, uint8_t* memory,
                                                    uint32_t desc, uint64_t peer) {
    constexpr int Vectors = NTile / 8;
    static_assert(Vectors == 16 || (Vectors >= 32 && Vectors % 32 == 0));
    constexpr int StrideV = ((Vectors == 16 || Vectors == 32 || Vectors == 64) &&
                             Project::ScratchBytes >= Rows * (Vectors + 1) * int(sizeof(uint4)))
                                ? (Vectors + 1) : Vectors;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp % Project::MWarps;
    const int warp_n = warp / Project::MWarps;
    static_assert(Project::ScratchBytes >= Rows * StrideV * int(sizeof(uint4)));
    auto* staging = reinterpret_cast<uint4*>(memory);
    constexpr int WarpsPerBlock = Project::Threads / 32;
    auto peer_at = [&](int i) {
        if constexpr (CacheReturnPeers)
            return reinterpret_cast<uint4*>(__shfl_sync(0xffffffffu, peer, i));
        return reinterpret_cast<uint4*>(p.peers[i] + p.return_offset);
    };
    const int rank = isa::first_lane(p.rank);
    const int scalar_column = isa::first_lane(column);
    static_assert(Project::NPanels == 2);
    static_assert(Rows <= WarpsPerBlock * 32);
    const int sub = lane & 3;
    // Overwrite AIU buffers only after their last consumer. Stage full
    // panels in the MMA return swizzle order expected by combine_bulk_role.
    isa::sync_tsm();
    #pragma unroll
    for (int m = 0; m < Project::MPanels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = (warp_m * Project::MPanels + m) * TileM + lane / 4 + r * 8;
            const uint32_t p0 = isa::bf16_pair(acc.block[m][0].v[2 * r], acc.block[m][0].v[2 * r + 1]);
            const uint32_t p1 = isa::bf16_pair(acc.block[m][0].v[2 * r + 4], acc.block[m][0].v[2 * r + 5]);
            const uint32_t p2 = isa::bf16_pair(acc.block[m][1].v[2 * r], acc.block[m][1].v[2 * r + 1]);
            const uint32_t p3 = isa::bf16_pair(acc.block[m][1].v[2 * r + 4], acc.block[m][1].v[2 * r + 5]);
            staging[row * StrideV + (warp_n >> 1) * 8 + sub * 2 + (warp_n & 1)] = uint4{p0, p1, p2, p3};
        }
    }
    isa::sync_tsm();
    const int scalar_warp = isa::first_lane(warp);
    const int rpw = isa::first_lane((live_rows + WarpsPerBlock - 1) / WarpsPerBlock);
    const int row_start = scalar_warp * rpw;
    const int fetch_row = row_start + lane;
    const bool valid_row = (lane < rpw) && (fetch_row < live_rows);
    const int owner = desc >> ReturnPeerShift;
    const uint64_t row_dst = reinterpret_cast<uint64_t>(
        peer_at(owner) + int64_t(desc & ReturnSlotMask) * (H / 8) + scalar_column * Vectors);
    const uint32_t valid_mask = isa::first_lane(__ballot_sync(0xffffffffu, valid_row));
    const uint32_t local_mask = isa::first_lane(__ballot_sync(0xffffffffu, valid_row && owner == rank));
    const uint32_t remote_mask = valid_mask & ~local_mask;
    if constexpr (Vectors > 32) {
        auto flush_wide = [&](uint32_t mask, auto is_local) {
            while (mask) {
                const int idx = isa::first_lane(__ffs(mask) - 1);
                mask &= mask - 1u;
                const int row = row_start + idx;
                const uint32_t lo = __shfl_sync(0xffffffffu, uint32_t(row_dst), idx);
                const uint32_t hi = __shfl_sync(0xffffffffu, uint32_t(row_dst >> 32), idx);
                auto* dst = reinterpret_cast<uint4*>(uint64_t(lo) | (uint64_t(hi) << 32)) + lane;
                uint4 payloads[Vectors / 32];
                #pragma unroll
                for (int c = 0; c < Vectors / 32; ++c)
                    payloads[c] = isa::load_bulk_shared_b32x4(staging + row * StrideV + c * 32, lane);
                #pragma unroll
                for (int c = 0; c < Vectors / 32; ++c) {
                    if constexpr (decltype(is_local)::value)
                        isa::store_bulk(dst + c * 32, payloads[c]);
                    else
                        isa::store_bulk_remote(dst + c * 32, payloads[c]);
                }
            }
        };
        flush_wide(remote_mask, std::false_type{});
        flush_wide(local_mask, std::true_type{});
        return;
    }
    auto flush_mask = [&](uint32_t mask, auto is_local) {
        auto load_one = [&](int idx) {
            const int row = row_start + isa::first_lane(idx);
            if constexpr (Vectors == 16)
                return isa::load_bulk_shared_b32x2(staging + row * StrideV, lane);
            else
                return isa::load_bulk_shared_b32x4(staging + row * StrideV, lane);
        };
        auto store_one = [&](int idx, auto payload) {
            const int sidx = isa::first_lane(idx);
            const uint32_t lo = __shfl_sync(0xffffffffu, uint32_t(row_dst), sidx);
            const uint32_t hi = __shfl_sync(0xffffffffu, uint32_t(row_dst >> 32), sidx);
            const uint64_t addr = uint64_t(lo) | (uint64_t(hi) << 32);
            if constexpr (Vectors == 16) {
                auto* dst = reinterpret_cast<uint2*>(addr) + lane;
                if constexpr (decltype(is_local)::value)
                    isa::store_bulk_b32x2(dst, payload);
                else
                    isa::store_bulk_remote_b32x2(dst, payload);
            } else {
                auto* dst = reinterpret_cast<uint4*>(addr) + lane;
                if constexpr (decltype(is_local)::value)
                    isa::store_bulk(dst, payload);
                else
                    isa::store_bulk_remote(dst, payload);
            }
        };
        while (mask & (mask - 1u)) {
            const int i0 = isa::first_lane(__ffs(mask) - 1);
            mask &= mask - 1u;
            const int i1 = isa::first_lane(__ffs(mask) - 1);
            mask &= mask - 1u;
            const auto p0 = load_one(i0);
            const auto p1 = load_one(i1);
            store_one(i0, p0);
            store_one(i1, p1);
        }
        if (mask) {
            const int i0 = isa::first_lane(__ffs(mask) - 1);
            store_one(i0, load_one(i0));
        }
    };
    flush_mask(remote_mask, std::false_type{});
    flush_mask(local_mask, std::true_type{});
}

// One warp owns a whole token. Routed rows reuse the first I bytes of
// their BF16 slot. TwoPass=true streams without staging VGPRs (keeping dispatch
// at <=80 VGPRs for 3-4 CTAs/CU); TwoPass=false keeps values in registers for
// single-pass HBM reads in pack_input_kernel, shared_kernel, and compute_queue.
template <bool Shared, int Width = I, bool AllowBulk = true, bool TwoPass = false>
__device__ __forceinline__ void quantize_row(const bf16* input, uint8_t* output, float* sf, bool fast_math = false) {
    constexpr int Vecs = Width / 8;
    constexpr int Quads = (Vecs + 31) / 32;
    constexpr bool CanBulk = AllowBulk && (Vecs % 32 == 0);
    const int lane = threadIdx.x % 32;
    const auto* src = reinterpret_cast<const uint4*>(input);
    const bool use_bulk = CanBulk && (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 127u) == 0u);
    uint32_t peak_bf16 = 0u;
    if constexpr (!TwoPass) {
        uint4 vals[Quads];
        if (use_bulk) {
            #pragma unroll
            for (int i = 0; i < Quads; ++i)
                vals[i] = isa::load_bulk(src + i * 32 + lane);
            #pragma unroll
            for (int i = 0; i < Quads; ++i) {
                const uint32_t w[4] = {vals[i].x, vals[i].y, vals[i].z, vals[i].w};
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    peak_bf16 = max(peak_bf16, max(w[k] & 0x7fffu, (w[k] >> 16) & 0x7fffu));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < Quads; ++i) {
                const int idx = i * 32 + lane;
                if (idx < Vecs)
                    vals[i] = isa::load_bypass(src + idx);
            }
            #pragma unroll
            for (int i = 0; i < Quads; ++i) {
                const int idx = i * 32 + lane;
                if (idx >= Vecs)
                    continue;
                const uint32_t w[4] = {vals[i].x, vals[i].y, vals[i].z, vals[i].w};
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    peak_bf16 = max(peak_bf16, max(w[k] & 0x7fffu, (w[k] >> 16) & 0x7fffu));
            }
        }
        #pragma unroll
        for (int mask = 16; mask; mask /= 2)
            peak_bf16 = max(peak_bf16, __shfl_xor_sync(0xffffffffu, peak_bf16, mask));
        const float maximum = fmaxf(__uint_as_float(peak_bf16 << 16), 1.e-10f);
        const float scale = Shared ? maximum * (1.f / 448.f)
                                   : fast_math ? maximum * __ppu_rcpf(448.f) : maximum / 448.f;
        const float inverse = fast_math ? __ppu_rcpf(scale) : 1.f / scale;
        if (lane == 0)
            isa::store_bypass(sf, scale);
        auto* mid = reinterpret_cast<uint2*>(output);
        auto pack = [inverse](uint32_t pair) -> uint32_t {
            const float lo = __uint_as_float(pair << 16);
            const float hi = __uint_as_float(pair & 0xffff0000u);
            return isa::fp8_pair(lo * inverse, hi * inverse);
        };
        if (use_bulk) {
            const int src0 = (lane & 15) * 2;
            #pragma unroll
            for (int i = 0; i < Quads; ++i) {
                const uint32_t lo_pair = pack(vals[i].x) | (pack(vals[i].y) << 16);
                const uint32_t hi_pair = pack(vals[i].z) | (pack(vals[i].w) << 16);
                const uint32_t a0 = __shfl_sync(0xffffffffu, lo_pair, src0);
                const uint32_t a1 = __shfl_sync(0xffffffffu, lo_pair, src0 + 1);
                const uint32_t b0 = __shfl_sync(0xffffffffu, hi_pair, src0);
                const uint32_t b1 = __shfl_sync(0xffffffffu, hi_pair, src0 + 1);
                const uint32_t out_x = lane < 16 ? ((a0 & 0xffffu) | (a1 << 16))
                                                 : ((a0 >> 16) | (a1 & 0xffff0000u));
                const uint32_t out_y = lane < 16 ? ((b0 & 0xffffu) | (b1 << 16))
                                                 : ((b0 >> 16) | (b1 & 0xffff0000u));
                isa::store_bulk_b32x2(mid + i * 32 + lane, uint2{out_x, out_y});
            }
        } else {
            #pragma unroll
            for (int i = 0; i < Quads; ++i) {
                const int idx = i * 32 + lane;
                if (idx < Vecs) {
                    const uint2 out_u2{pack(vals[i].x) | (pack(vals[i].y) << 16),
                                       pack(vals[i].z) | (pack(vals[i].w) << 16)};
                    isa::store_bypass(mid + idx, out_u2);
                }
            }
        }
        return;
    }
    if (use_bulk) {
        #pragma unroll 1
        for (int i = 0; i < Quads; ++i) {
            const uint4 raw = isa::load_bulk(src + i * 32 + lane);
            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                peak_bf16 = max(peak_bf16, max(w[k] & 0x7fffu, (w[k] >> 16) & 0x7fffu));
        }
    } else {
        #pragma unroll 1
        for (int i = 0; i < Quads; ++i) {
            const int idx = i * 32 + lane;
            if (idx >= Vecs)
                continue;
            const uint4 raw = isa::load_bypass(src + idx);
            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                peak_bf16 = max(peak_bf16, max(w[k] & 0x7fffu, (w[k] >> 16) & 0x7fffu));
        }
    }
    #pragma unroll
    for (int mask = 16; mask; mask /= 2)
        peak_bf16 = max(peak_bf16, __shfl_xor_sync(0xffffffffu, peak_bf16, mask));
    const float maximum = fmaxf(__uint_as_float(peak_bf16 << 16), 1.e-10f);
    const float scale = Shared ? maximum * (1.f / 448.f)
                               : fast_math ? maximum * __ppu_rcpf(448.f) : maximum / 448.f;
    const float inverse = fast_math ? __ppu_rcpf(scale) : 1.f / scale;
    if (lane == 0)
        isa::store_bypass(sf, scale);
    auto* mid = reinterpret_cast<uint2*>(output);
    auto pack = [inverse](uint32_t pair) -> uint32_t {
        const float lo = __uint_as_float(pair << 16);
        const float hi = __uint_as_float(pair & 0xffff0000u);
        return isa::fp8_pair(lo * inverse, hi * inverse);
    };
    if (use_bulk) {
        const int src0 = (lane & 15) * 2;
        #pragma unroll 1
        for (int i = 0; i < Quads; ++i) {
            const uint4 raw = isa::load_bulk(src + i * 32 + lane);
            const uint32_t lo_pair = pack(raw.x) | (pack(raw.y) << 16);
            const uint32_t hi_pair = pack(raw.z) | (pack(raw.w) << 16);
            const uint32_t a0 = __shfl_sync(0xffffffffu, lo_pair, src0);
            const uint32_t a1 = __shfl_sync(0xffffffffu, lo_pair, src0 + 1);
            const uint32_t b0 = __shfl_sync(0xffffffffu, hi_pair, src0);
            const uint32_t b1 = __shfl_sync(0xffffffffu, hi_pair, src0 + 1);
            const uint32_t out_x = lane < 16 ? ((a0 & 0xffffu) | (a1 << 16))
                                             : ((a0 >> 16) | (a1 & 0xffff0000u));
            const uint32_t out_y = lane < 16 ? ((b0 & 0xffffu) | (b1 << 16))
                                             : ((b0 >> 16) | (b1 & 0xffff0000u));
            isa::store_bulk_b32x2(mid + i * 32 + lane, uint2{out_x, out_y});
        }
    } else {
        #pragma unroll 1
        for (int i = 0; i < Quads; ++i) {
            const int idx = i * 32 + lane;
            if (idx < Vecs) {
                const uint4 raw = isa::load_bypass(src + idx);
                const uint2 out_u2{pack(raw.x) | (pack(raw.y) << 16), pack(raw.z) | (pack(raw.w) << 16)};
                isa::store_bypass(mid + idx, out_u2);
            }
        }
    }
}

// Weight the BF16 returns in top-k order, then round before adding the shared expert.
template <int BlockThreads, bool OneToken, bool FullToken = false, bool PrefetchShared = false>
__device__ __forceinline__ void combine_bulk_role(const Launch& p, uint32_t epoch) {
    if (p.tokens <= 0)
        return;
    static_assert(!PrefetchShared || FullToken);
    constexpr int WarpsPerBlock = BlockThreads / 32;
    constexpr int ChunksPerRow = H / 256;
    static_assert(H % 256 == 0);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int total_chunks = p.tokens * ChunksPerRow;
    const int first_idx = FullToken ? int(blockIdx.x) * ChunksPerRow + warp
                                    : int(blockIdx.x) * WarpsPerBlock + warp;
    if (first_idx >= total_chunks)
        return;

    const auto* local_buf = p.peers[p.rank];
    const auto* ids = p.topk_idx;
    const auto* weights = p.topk_weights;
    const auto* returns_base = reinterpret_cast<const uint4*>(local_buf + p.return_offset);
    const bool has_shared = PrefetchShared || p.shared_x != nullptr;
    const bool out_aligned128 = (reinterpret_cast<uintptr_t>(p.out) & 127u) == 0u;
    const bool out_aligned4 = (reinterpret_cast<uintptr_t>(p.out) & 3u) == 0u;
    constexpr uint32_t DenseMask = (1u << TopK) - 1u;

    auto route_mask = [&](int idx) -> uint32_t {
        const int token = idx / ChunksPerRow;
        const int64_t first_route = int64_t(token) * TopK;
        const uint64_t exp = lane < TopK ? uint64_t(isa::load_bypass(ids + first_route + lane)) : uint64_t(Experts);
        const uint32_t valid = __ballot_sync(0xffffffffu, exp < uint64_t(Experts));
        // The JIT pads MaxRanks to at least eight for smaller groups.
        constexpr int LocalExperts = Experts >= MaxRanks ? Experts / MaxRanks : 1;
        const int owner = p.ranks == MaxRanks ? int(exp) / LocalExperts : int(exp) / (Experts / p.ranks);
        bool seen = exp >= uint64_t(Experts);
        while (__ballot_sync(0xffffffffu, seen) != 0xffffffffu) {
            if (!seen)
                seen = isa::load_bypass(header(p, p.rank).outputs_ready + owner) == epoch;
            if (__ballot_sync(0xffffffffu, seen) != 0xffffffffu)
                isa::pause();
        }
        // All return/shared payloads below are loaded via bypass (ldbl_bulk),
        // so avoid a per-CTA CE-L2 WBINV acquire after observing outputs_ready.
        asm volatile("" ::: "memory");
        __syncwarp();
        return valid;
    };

    // Each warp handles one chunk per pass. All warps in a compact CTA
    // share a token, so warp zero publishes its mask once per token.
    auto get_valid = [&](int idx) -> uint32_t {
        if constexpr (OneToken) {
            static_assert(ChunksPerRow % WarpsPerBlock == 0);
            __shared__ uint32_t mask;
            if (warp == 0) {
                const auto valid = route_mask(idx);
                if (!lane)
                    mask = valid;
            }
            __syncthreads();
            return mask;
        } else {
            return route_mask(idx);
        }
    };

    auto issue_loads = [&](int idx, uint32_t valid, uint4 (&dst)[TopK], uint4& sdst, bool skip_shared = false) {
        const int token = idx / ChunksPerRow;
        const int chunk = idx % ChunksPerRow;
        const int64_t first_route = int64_t(token) * TopK;
        const int64_t chunk_vec_base = int64_t(chunk) * 32;
        if (!skip_shared) {
            if (has_shared) {
                const uint4* ssrc = reinterpret_cast<const uint4*>(p.shared_out) + int64_t(token) * (H / 8) + chunk_vec_base;
                sdst = isa::load_bulk(ssrc + lane);
            } else {
                sdst = {0u, 0u, 0u, 0u};
            }
        }
        if (valid == DenseMask) {
            #pragma unroll
            for (int slot = 0; slot < TopK; ++slot) {
                const uint4* src = returns_base + (first_route + slot) * (H / 8) + chunk_vec_base;
                dst[slot] = isa::load_bulk(src + lane);
            }
        } else {
            #pragma unroll
            for (int slot = 0; slot < TopK; ++slot) {
                if (valid & (1u << slot)) {
                    const uint4* src = returns_base + (first_route + slot) * (H / 8) + chunk_vec_base;
                    dst[slot] = isa::load_bulk(src + lane);
                } else {
                    dst[slot] = {0u, 0u, 0u, 0u};
                }
            }
        }
    };

    auto reduce_and_store = [&](int idx, const float (&prefetched)[TopK], uint32_t valid,
                                const uint4 (&src)[TopK], uint4 svec) {
        const int token = idx / ChunksPerRow;
        const int chunk = idx % ChunksPerRow;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int slot = 0; slot < TopK; ++slot) {
            if (!(valid & (1u << slot)))
                continue;
            const float wt = prefetched[slot];
            if (wt == 0.f)
                continue;
            const uint32_t w[4] = {src[slot].x, src[slot].y, src[slot].z, src[slot].w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float lo = isa::unpack_bf16(w[i], 0);
                const float hi = isa::unpack_bf16(w[i], 1);
                acc[2 * i] += lo * wt;
                acc[2 * i + 1] += hi * wt;
            }
        }
        const uint32_t sw[4] = {svec.x, svec.y, svec.z, svec.w};
        uint32_t pairs[4];
        if (has_shared) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float lo = isa::round_bf16(acc[2 * i]) + isa::unpack_bf16(sw[i], 0);
                const float hi = isa::round_bf16(acc[2 * i + 1]) + isa::unpack_bf16(sw[i], 1);
                pairs[i] = isa::bf16_pair(lo, hi);
            }
        } else {
            // Adding a dummy +0 would erase routed BF16 negative zeros.
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                pairs[i] = isa::bf16_pair(acc[2 * i], acc[2 * i + 1]);
        }
        const int src_l = ((lane & 3) << 3) | (((lane >> 4) & 1) << 2) | ((lane >> 2) & 3);
        uint4 out_vec;
        out_vec.x = __shfl_sync(0xffffffffu, pairs[0], src_l);
        out_vec.y = __shfl_sync(0xffffffffu, pairs[1], src_l);
        out_vec.z = __shfl_sync(0xffffffffu, pairs[2], src_l);
        out_vec.w = __shfl_sync(0xffffffffu, pairs[3], src_l);

        bf16* out_chunk = p.out + int64_t(token) * H + int64_t(chunk) * 256;
        if (out_aligned128) {
            isa::store_bulk(reinterpret_cast<uint4*>(out_chunk) + lane, out_vec);
        } else if (out_aligned4) {
            const uint32_t ow[4] = {out_vec.x, out_vec.y, out_vec.z, out_vec.w};
            auto* dst32 = reinterpret_cast<uint32_t*>(out_chunk);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                dst32[i * 32 + lane] = ow[i];
        } else {
            const uint32_t ow[4] = {out_vec.x, out_vec.y, out_vec.z, out_vec.w};
            auto* dst16 = reinterpret_cast<uint16_t*>(out_chunk);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int off = (i * 32 + lane) * 2;
                dst16[off] = uint16_t(ow[i]);
                dst16[off + 1] = uint16_t(ow[i] >> 16);
            }
        }
    };

    auto combine_chunk = [&](int cur_idx) {
        uint4 buf[TopK];
        uint4 s0{0u, 0u, 0u, 0u};
        const int cur_token = cur_idx / ChunksPerRow;
        float route_weights[TopK];
        #pragma unroll
        for (int slot = 0; slot < TopK; ++slot)
            route_weights[slot] = weights[int64_t(cur_token) * TopK + slot];
        if (has_shared) {
            const uint4* ssrc = reinterpret_cast<const uint4*>(p.shared_out) +
                                int64_t(cur_token) * (H / 8) + int64_t(cur_idx % ChunksPerRow) * 32;
            s0 = isa::load_bulk(ssrc + lane);
        }
        const uint32_t cur_valid = get_valid(cur_idx);
        issue_loads(cur_idx, cur_valid, buf, s0, true);
        isa::wait_loads();
        reduce_and_store(cur_idx, route_weights, cur_valid, buf, s0);
    };
    if constexpr (FullToken) {
        static_assert(ChunksPerRow % WarpsPerBlock == 0);
        constexpr int Passes = ChunksPerRow / WarpsPerBlock;
        for (int token = int(blockIdx.x); token < p.tokens; token += int(gridDim.x)) {
            const int base_idx = token * ChunksPerRow + warp;
            float route_weights[TopK];
            #pragma unroll
            for (int slot = 0; slot < TopK; ++slot)
                route_weights[slot] = weights[int64_t(token) * TopK + slot];
            uint4 buf[2][TopK];
            uint4 s[2];
            if constexpr (PrefetchShared) {
                constexpr int PrefetchPasses = Passes < 2 ? Passes : 2;
                const auto* local = reinterpret_cast<const uint4*>(p.shared_out) + int64_t(token) * (H / 8);
                #pragma unroll
                for (int pass = 0; pass < PrefetchPasses; ++pass)
                    s[pass] = isa::load_bulk(local + (warp + pass * WarpsPerBlock) * 32 + lane);
            } else if (has_shared) {
                const auto* local = reinterpret_cast<const uint4*>(p.shared_out) + int64_t(token) * (H / 8);
                s[0] = isa::load_bulk(local + warp * 32 + lane);
            } else {
                s[0] = {0u, 0u, 0u, 0u};
            }
            const uint32_t cur_valid = get_valid(base_idx);
            issue_loads(base_idx, cur_valid, buf[0], s[0], true);
            if (Passes > 1 && cur_valid == DenseMask) {
                issue_loads(base_idx + WarpsPerBlock, cur_valid, buf[1], s[1], PrefetchShared);
                #pragma unroll
                for (int pass = 0; pass < Passes; ++pass) {
                    const int cur = pass & 1;
                    if (pass + 1 < Passes) {
                        const bool next_has_s = has_shared && !(PrefetchShared && pass == 0);
                        next_has_s ? isa::wait_loads(TopK + 1) : isa::wait_loads(TopK);
                    } else {
                        isa::wait_loads(0);
                    }
                    reduce_and_store(base_idx + pass * WarpsPerBlock, route_weights, cur_valid, buf[cur], s[cur]);
                    if (pass + 2 < Passes)
                        issue_loads(base_idx + (pass + 2) * WarpsPerBlock, cur_valid, buf[cur], s[cur], false);
                }
            } else {
                #pragma unroll
                for (int pass = 0; pass < Passes; ++pass) {
                    const int cur = pass & 1, nxt = cur ^ 1;
                    isa::wait_loads(0);
                    if (pass + 1 < Passes)
                        issue_loads(base_idx + (pass + 1) * WarpsPerBlock, cur_valid, buf[nxt], s[nxt], PrefetchShared && pass == 0);
                    reduce_and_store(base_idx + pass * WarpsPerBlock, route_weights, cur_valid, buf[cur], s[cur]);
                }
            }
        }
    } else if constexpr (OneToken) {
        combine_chunk(first_idx);
    } else {
        const int stride = int(gridDim.x) * WarpsPerBlock;
        #pragma unroll 1
        for (int idx = first_idx; idx < total_chunks; idx += stride)
            combine_chunk(idx);
    }
    isa::wait_stores();
}

}  // namespace sp_moe
