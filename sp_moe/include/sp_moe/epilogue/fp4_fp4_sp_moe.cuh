#pragma once

#include <sp_moe/comm/peer.cuh>
#include <sp_moe/layout/fp4_fp4_sp_moe.cuh>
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
__global__ void make_silu_table(float* table) {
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

template <int MTiles>
__device__ __forceinline__ void routed_store(const Launch& p, const mma::Accumulator (&acc)[MTiles][4],
                                             int rows, int base, int column, int lane, int row_offset = 0) {
    #pragma unroll
    for (int m = 0; m < MTiles; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            if (row >= rows)
                continue;
            auto* vector = return_row(p, base + row) + column * 8 + (lane % 4) * 2;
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
    } else if constexpr (StageStore && (Project::MPanels >= 4 || (Project::MPanels == 2 && Project::MWarps == 4)) &&
                         (Project::NWarps == 2 || Project::NWarps == 4) &&
                         Project::ScratchBytes >= Project::MWarps * Project::MPanels * TileM * (Project::NWarps * 8 + 1) * int(sizeof(uint4))) {
        shared_store_staged<Project>(p, acc, rows, base, task, memory);
    } else {
        shared_store<Project::MPanels, Coalesce>(p, acc.block, rows, base, logical_column, lane, row_offset);
    }
}

// Four lanes share one K32 scale. Quantize the FP32 SwiGLU result directly.
template <int Rows, int Panels, bool FullPanel, bool PairPeak>
__device__ __forceinline__ void activate(const Launch& p, const mma::Accumulator (&acc)[Panels][4],
                                         int rows, int base, int panel_base, int column) {
    const int lane = threadIdx.x % 32;
    const int sub = lane % 4;
    #pragma unroll
    for (int m = 0; m < Panels; ++m) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            // All lanes must participate in the full-mask shuffles below.
            // Padding stays in this slot. W2 only consumes live rows.
            // Skip empty groups uniformly when clipping a partial panel.
            const int first = panel_base + 16 * m + half * 8;
            if constexpr (!FullPanel) {
                if (first >= rows)
                    continue;
            }
            const int row = first + lane / 4;
            const int dest = base + row;
            // Two independent maxima shorten the reduction chain on larger projections.
            constexpr int Chains = PairPeak ? 2 : 1;
            float values[8], maxima[Chains] = {};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = (i & 1) + (i & 2) * 2 + half * 2;
                values[i] = swiglu(acc[m][i / 4].v[j], acc[m][i / 4 + 2].v[j], p.clamp);
                maxima[i % Chains] = fmaxf(maxima[i % Chains], fabsf(values[i]));
            }
            float peak = maxima[0];
            if constexpr (PairPeak)
                peak = fmaxf(peak, maxima[1]);
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1, 4));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2, 4));
            // ceil_pow2(amax / 6) changes exponent just above a significand of 1.5.
            const uint32_t bits = __float_as_uint(fmaxf(peak, 1.e-10f));
            // Adding 2^22 - 1 carries into the exponent only above that threshold.
            const uint32_t exponent = PairPeak ? ((bits + 0x3fffffu) >> 23) - 2u :
                                               (bits >> 23) - 2 + ((bits & 0x7fffffu) > 0x400000u);
            const float inv = __uint_as_float((254 - exponent) << 23);
            auto* out = p.mid + int64_t(dest) * (I / 2) + column * 16;
            // Transpose four lanes of strided bytes into four aligned words.
            // XOR partners always belong to the same live K32 group.
            uint32_t bytes = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                bytes |= uint32_t(isa::fp4_pair(values[2 * i] * inv, values[2 * i + 1] * inv)) << (i * 8);
            const uint32_t a = __shfl_xor_sync(0xffffffff, bytes, 1, 4);
            const uint32_t col = __byte_perm(bytes, a, (sub & 1) ? 0x3715 : 0x6240);
            const uint32_t other = __shfl_xor_sync(0xffffffff, col, 2, 4);
            const uint32_t packed = __byte_perm(col, other, sub < 2 ? 0x5410 : 0x3276);
            isa::store_bypass(reinterpret_cast<uint32_t*>(out) + sub, packed);
            if (sub == 0) {
                const int64_t group = int64_t(base) * (I / 32) + (column / 2 * Rows + row) * 2;
                isa::store_bypass(p.mid_sf + group + column % 2, uint8_t(exponent));
            }
        }
    }
}

// Stage quantized MXFP4 outputs and scales in TSM to emit coalesced full-width
// bypass stores per row and coalesced uint4 scale stores.
template <int Rows, int ProjectRows, int NTile, typename Project, bool FullPanel>
__device__ __forceinline__ void activate_staged(const Launch& p, const mma::Accumulator (&acc)[Project::MPanels][4],
                                                int rows, int base, int col, uint8_t* memory) {
    constexpr int RowU32 = Project::NWarps * 4;
    constexpr int StrideU32 = RowU32 + 4;
    constexpr int Pairs = Project::NWarps / 2;
    constexpr int StageBytes = ProjectRows * (StrideU32 * 4 + Project::NWarps);
    static_assert(Project::ScratchBytes >= StageBytes && (I / 2) % 16 == 0 && (NTile / 4) % 16 == 0);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int sub = lane % 4;
    const int warp_m = warp % Project::MWarps;
    const int warp_n = warp / Project::MWarps;
    const int panel_base = warp_m * 16 * Project::MPanels;
    auto* mid_s = reinterpret_cast<uint32_t*>(memory);
    auto* sf_s = memory + ProjectRows * StrideU32 * 4;
    isa::sync_tsm();
    #pragma unroll
    for (int m = 0; m < Project::MPanels; ++m) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int first = panel_base + 16 * m + half * 8;
            if constexpr (!FullPanel) {
                if (first >= rows)
                    continue;
            }
            const int row = first + lane / 4;
            float values[8], m0 = 0.f, m1 = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = (i & 1) + (i & 2) * 2 + half * 2;
                values[i] = swiglu(acc[m][i / 4].v[j], acc[m][i / 4 + 2].v[j], p.clamp);
                if (i & 1) m1 = fmaxf(m1, fabsf(values[i]));
                else       m0 = fmaxf(m0, fabsf(values[i]));
            }
            float peak = fmaxf(m0, m1);
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1, 4));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2, 4));
            const uint32_t bits = __float_as_uint(fmaxf(peak, 1.e-10f));
            const uint32_t exponent = ((bits + 0x3fffffu) >> 23) - 2u;
            const float inv = __uint_as_float((254 - exponent) << 23);
            uint32_t bytes = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                bytes |= uint32_t(isa::fp4_pair(values[2 * i] * inv, values[2 * i + 1] * inv)) << (i * 8);
            const uint32_t a = __shfl_xor_sync(0xffffffff, bytes, 1, 4);
            const uint32_t packed_col = __byte_perm(bytes, a, (sub & 1) ? 0x3715 : 0x6240);
            const uint32_t other = __shfl_xor_sync(0xffffffff, packed_col, 2, 4);
            const uint32_t packed = __byte_perm(packed_col, other, sub < 2 ? 0x5410 : 0x3276);
            mid_s[row * StrideU32 + warp_n * 4 + sub] = packed;
            if (sub == 0)
                sf_s[((warp_n / 2) * ProjectRows + row) * 2 + (warp_n & 1)] = uint8_t(exponent);
        }
    }
    isa::sync_tsm();
    constexpr int RowU4 = Project::NWarps;
    constexpr int StrideU4 = StrideU32 / 4;
    constexpr int MidRowU4 = (I / 2) / 16;
    const auto* mid_u4 = reinterpret_cast<const uint4*>(mid_s);
    auto* dst_base = reinterpret_cast<uint4*>(p.mid + int64_t(base) * (I / 2) + col * (NTile / 4));
    const int total_u4 = rows * RowU4;
    for (int i = tid; i < total_u4; i += Project::Threads) {
        const int r = i / RowU4;
        const int v = i % RowU4;
        isa::store_bypass(dst_base + int64_t(r) * MidRowU4 + v, mid_u4[r * StrideU4 + v]);
    }
    const auto* sf_u16 = reinterpret_cast<const uint16_t*>(sf_s);
    auto* sf_dst = reinterpret_cast<uint16_t*>(p.mid_sf) + int64_t(base) * (I / 64) + int64_t(col * Pairs) * Rows;
    if constexpr (Rows % 8 == 0 && ProjectRows % 8 == 0) {
        const int vecs = rows / 8;
        const int total_sf_u4 = Pairs * vecs;
        for (int i = tid; i < total_sf_u4; i += Project::Threads) {
            const int pair = i / vecs;
            const int v = i % vecs;
            const uint4 val = reinterpret_cast<const uint4*>(sf_u16 + pair * ProjectRows)[v];
            isa::store_bypass(reinterpret_cast<uint4*>(sf_dst + int64_t(pair) * Rows) + v, val);
        }
        const int tail_start = vecs * 8;
        if (tail_start < rows) {
            const int rem = rows - tail_start;
            for (int i = tid; i < Pairs * rem; i += Project::Threads) {
                const int pair = i / rem;
                const int r = tail_start + i % rem;
                isa::store_bypass(sf_dst + int64_t(pair) * Rows + r, sf_u16[pair * ProjectRows + r]);
            }
        }
    } else {
        #pragma unroll
        for (int pair = 0; pair < Pairs; ++pair) {
            for (int r = tid; r < rows; r += Project::Threads)
                isa::store_bypass(sf_dst + int64_t(pair) * Rows + r, sf_u16[pair * ProjectRows + r]);
        }
    }
}

template <int Rows, int NTile, typename Project, bool StagePadding>
__device__ __forceinline__ void routed_staged_store(const Launch& p, const typename Project::Result& acc,
                                                    int live_rows, int base, int column, uint8_t* memory) {
    constexpr int Vectors = NTile / 8;
    static_assert(Vectors == 16 || (Vectors >= 32 && Vectors % 32 == 0));
    // Pad row stride by one uint4 when scratch allows to avoid shared bank conflicts.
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
    constexpr int Batch = 2;
    constexpr int WarpsPerBlock = Project::Threads / 32;
    // The staging area overlays the AIU buffers after their last consumer.
    isa::sync_tsm();
    #pragma unroll
    for (int m = 0; m < Project::MPanels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (Project::SplitColumns) {
                // The two packed halves cover the same N32 columns in
                // different M groups. Scatter only the live rows below.
                const int row = m * TileM + lane / 4 + r * 8;
                const auto packed = pack_return_row(acc.block[m], r);
                auto* dst = staging + row * StrideV + warp_n * 8 + (lane % 4) * 2 + warp_m;
                dst[0] = packed.first;
                dst[Project::MPanels * TileM * StrideV] = packed.second;
            } else {
                const int row = (warp_m * Project::MPanels + m) * TileM + lane / 4 + r * 8;
                if (!StagePadding && row >= live_rows)
                    continue;
                const auto packed = pack_return_row(acc.block[m], r);
                auto* lane_values = staging + row * StrideV + warp_n * 8 + (lane % 4) * 2;
                lane_values[0] = packed.first;
                lane_values[1] = packed.second;
            }
        }
    }
    // Overlap peer-table and return-descriptor bypass loads with the staging barrier.
    const uint64_t low = reinterpret_cast<uint64_t>(p.peers[MaxRanks > 32 ? lane : lane % p.ranks]);
    uint64_t high = 0;
    if constexpr (MaxRanks > 32) {
        if (lane + 32 < p.ranks)
            high = reinterpret_cast<uint64_t>(p.peers[lane + 32]);
    }
    static_assert(Rows <= WarpsPerBlock * 32);
    const int scalar_warp = isa::first_lane(warp);
    const int rpw = isa::first_lane((live_rows + WarpsPerBlock - 1) / WarpsPerBlock);
    const int warp_start = scalar_warp * rpw;
    const int warp_rows = max(0, min(rpw, live_rows - warp_start));
    const bool valid_lane = lane < warp_rows;
    const uint32_t desc = valid_lane
        ? isa::load_bypass(p.return_rows + base + warp_start + lane) : 0u;
    isa::sync_tsm();
    auto peer_at = [&](int i) {
        const uint32_t lo_l = __shfl_sync(0xffffffffu, uint32_t(low), i & 31);
        const uint32_t hi_l = __shfl_sync(0xffffffffu, uint32_t(low >> 32), i & 31);
        if constexpr (MaxRanks > 32) {
            const uint32_t lo_h = __shfl_sync(0xffffffffu, uint32_t(high), i & 31);
            const uint32_t hi_h = __shfl_sync(0xffffffffu, uint32_t(high >> 32), i & 31);
            const bool hi_half = i >= 32;
            return reinterpret_cast<uint8_t*>(
                uint64_t(hi_half ? lo_h : lo_l) | (uint64_t(hi_half ? hi_h : hi_l) << 32));
        }
        return reinterpret_cast<uint8_t*>(uint64_t(lo_l) | (uint64_t(hi_l) << 32));
    };
    const int rank = isa::first_lane(p.rank);
    const int scalar_column = isa::first_lane(column);
    if constexpr (Vectors > 32) {
        // A wide stripe spans multiple contiguous warp transfers to the same peer.
        // Issue remote peer stores before local stores with branchless masks.
        const int owner = desc >> ReturnPeerShift;
        const uint64_t row_dst = reinterpret_cast<uint64_t>(
            reinterpret_cast<uint4*>(peer_at(owner) + p.return_offset) +
            int64_t(desc & ReturnSlotMask) * (H / 8) + scalar_column * Vectors);
        const uint32_t valid_mask = isa::first_lane(__ballot_sync(0xffffffffu, valid_lane));
        const uint32_t local_mask = isa::first_lane(__ballot_sync(0xffffffffu, valid_lane && owner == rank));
        const uint32_t remote_mask = valid_mask & ~local_mask;
        auto flush_wide = [&](uint32_t mask, auto is_local) {
            while (mask) {
                const int idx = isa::first_lane(__ffs(mask) - 1);
                mask &= mask - 1u;
                const int row = warp_start + idx;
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
    if constexpr (Vectors == 16 || Rows <= WarpsPerBlock * 32) {
        // Pre-resolve each lane's destination row address and split warp rows into
        // branchless remote and local bitmasks (issuing remote stores first).
        const int owner = desc >> ReturnPeerShift;
        const uint64_t row_dst = reinterpret_cast<uint64_t>(
            reinterpret_cast<uint4*>(peer_at(owner) + p.return_offset) +
            int64_t(desc & ReturnSlotMask) * (H / 8) + scalar_column * Vectors);
        const uint32_t valid_mask = isa::first_lane(__ballot_sync(0xffffffffu, valid_lane));
        const uint32_t local_mask = isa::first_lane(__ballot_sync(0xffffffffu, valid_lane && owner == rank));
        const uint32_t remote_mask = valid_mask & ~local_mask;
        auto flush_mask = [&](uint32_t mask, auto is_local) {
            auto load_one = [&](int idx) {
                const int row = warp_start + isa::first_lane(idx);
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
        return;
    }
}

// One warp quantizes one shared-expert row.
__device__ __forceinline__ void quantize_shared_row(const Launch& p, int row) {
    static_assert(I % 8 == 0);
    constexpr int Vecs = I / 8;
    constexpr int Quads = (Vecs + 31) / 32;
    const int lane = threadIdx.x % 32;
    const auto* src = reinterpret_cast<const uint4*>(p.shared_act + int64_t(row) * I);
    // Keep each BF16 pair packed across the maximum reduction.
    // Expand it again only when the row scale is ready.
    constexpr bool BulkRow = (Vecs % 32 == 0);
    uint4 values[Quads];
    uint32_t peak_bf16 = 0u;
    #pragma unroll
    for (int i = 0; i < Quads; ++i) {
        const int idx = i * 32 + lane;
        if constexpr (!BulkRow) {
            if (idx >= Vecs)
                continue;
        }
        const uint4 raw = BulkRow ? isa::load_bulk(src + idx) : isa::load_bypass(src + idx);
        values[i] = raw;
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            peak_bf16 = max(peak_bf16, max(w[k] & 0x7fffu, (w[k] >> 16) & 0x7fffu));
    }
    for (int mask = 16; mask; mask /= 2)
        peak_bf16 = max(peak_bf16, __shfl_xor_sync(0xffffffffu, peak_bf16, mask));
    const float maximum = fmaxf(__uint_as_float(peak_bf16 << 16), 1.e-10f);
    const float scale = maximum * (1.f / 448.f);
    const float inverse = 1.f / scale;
    if (lane == 0)
        isa::store_bypass(p.shared_mid_sf + row, scale);
    auto* mid = reinterpret_cast<uint2*>(p.shared_mid + int64_t(row) * I);
    #pragma unroll
    for (int i = 0; i < Quads; ++i) {
        const int idx = i * 32 + lane;
        if (BulkRow || idx < Vecs) {
            const uint4 raw = values[i];
            auto pack = [inverse](uint32_t pair) -> uint32_t {
                const float lo = __uint_as_float(pair << 16);
                const float hi = __uint_as_float(pair & 0xffff0000u);
                return isa::fp8_pair(lo * inverse, hi * inverse);
            };
            const uint32_t lo_pair = pack(raw.x) | (pack(raw.y) << 16);
            const uint32_t hi_pair = pack(raw.z) | (pack(raw.w) << 16);
            if constexpr (BulkRow) {
                // load_bulk_b32x4 delivers SoA words {lane, lane+32, lane+64, lane+96};
                // repack into SoA u32 pairs {lane, lane+32} for store_bulk_b32x2.
                const int src0 = (lane & 15) * 2;
                const uint32_t a0 = __shfl_sync(0xffffffffu, lo_pair, src0);
                const uint32_t a1 = __shfl_sync(0xffffffffu, lo_pair, src0 + 1);
                const uint32_t b0 = __shfl_sync(0xffffffffu, hi_pair, src0);
                const uint32_t b1 = __shfl_sync(0xffffffffu, hi_pair, src0 + 1);
                const uint32_t out_x = lane < 16 ? ((a0 & 0xffffu) | (a1 << 16))
                                                 : ((a0 >> 16) | (a1 & 0xffff0000u));
                const uint32_t out_y = lane < 16 ? ((b0 & 0xffffu) | (b1 << 16))
                                                 : ((b0 >> 16) | (b1 & 0xffff0000u));
                isa::store_bulk_b32x2(mid + idx, uint2{out_x, out_y});
            } else {
                isa::store_bypass(mid + idx, uint2{lo_pair, hi_pair});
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
        if (valid == DenseMask) {
            #pragma unroll
            for (int slot = 0; slot < TopK; ++slot) {
                const float wt = prefetched[slot];
                const uint32_t w[4] = {src[slot].x, src[slot].y, src[slot].z, src[slot].w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float lo = isa::unpack_bf16(w[i], 0);
                    const float hi = isa::unpack_bf16(w[i], 1);
                    acc[2 * i] += lo * wt;
                    acc[2 * i + 1] += hi * wt;
                }
            }
        } else {
            #pragma unroll
            for (int slot = 0; slot < TopK; ++slot) {
                if (!(valid & (1u << slot)))
                    continue;
                const float wt = prefetched[slot];
                const uint32_t w[4] = {src[slot].x, src[slot].y, src[slot].z, src[slot].w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float lo = isa::unpack_bf16(w[i], 0);
                    const float hi = isa::unpack_bf16(w[i], 1);
                    acc[2 * i] += lo * wt;
                    acc[2 * i + 1] += hi * wt;
                }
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
        // Routing weights and shared-expert outputs are local. Fetch them
        // before waiting for peer returns.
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
        __shared__ uint32_t s_valid, s_ready;
        auto issue_masked = [&](int idx, uint32_t mask, uint4 (&dst)[TopK]) {
            const int token = idx / ChunksPerRow;
            const int chunk = idx % ChunksPerRow;
            const int64_t first_route = int64_t(token) * TopK;
            const int64_t chunk_vec_base = int64_t(chunk) * 32;
            #pragma unroll
            for (int slot = 0; slot < TopK; ++slot) {
                if (mask & (1u << slot)) {
                    const uint4* src = returns_base + (first_route + slot) * (H / 8) + chunk_vec_base;
                    dst[slot] = isa::load_bulk(src + lane);
                }
            }
        };
        for (int token = int(blockIdx.x); token < p.tokens; token += int(gridDim.x)) {
            const int base_idx = token * ChunksPerRow + warp;
            float route_weights[TopK];
            #pragma unroll
            for (int slot = 0; slot < TopK; ++slot)
                route_weights[slot] = weights[int64_t(token) * TopK + slot];
            uint4 buf[2][TopK];
            uint4 s[2];
            if constexpr (PrefetchShared) {
                static_assert(Passes >= 2);
                const auto* local = reinterpret_cast<const uint4*>(p.shared_out) + int64_t(token) * (H / 8);
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass)
                    s[pass] = isa::load_bulk(local + (warp + pass * WarpsPerBlock) * 32 + lane);
            } else if (has_shared) {
                // Overlap the first shared-output fragment load with peer wait.
                const auto* local = reinterpret_cast<const uint4*>(p.shared_out) + int64_t(token) * (H / 8);
                s[0] = isa::load_bulk(local + warp * 32 + lane);
            } else {
                s[0] = {0u, 0u, 0u, 0u};
                s[1] = {0u, 0u, 0u, 0u};
            }
            if constexpr (Passes >= 2) {
                constexpr int LocalExperts = Experts >= MaxRanks ? Experts / MaxRanks : 1;
                int owner = 0;
                bool seen = true;
                if (warp == 0) {
                    const int64_t first_route = int64_t(token) * TopK;
                    const uint64_t exp = lane < TopK ? uint64_t(isa::load_bypass(ids + first_route + lane)) : uint64_t(Experts);
                    const bool active = exp < uint64_t(Experts);
                    const uint32_t valid = __ballot_sync(0xffffffffu, active);
                    owner = p.ranks == MaxRanks ? int(exp) / LocalExperts : int(exp) / (Experts / p.ranks);
                    seen = !active || isa::load_bypass(header(p, p.rank).outputs_ready + owner) == epoch;
                    const uint32_t ready0 = __ballot_sync(0xffffffffu, active && seen);
                    if (!lane) {
                        s_valid = valid;
                        s_ready = ready0;
                    }
                }
                __syncthreads();
                const uint32_t cur_valid = s_valid;
                const uint32_t cur_ready = s_ready;
                const uint32_t pending = cur_valid & ~cur_ready;
                if (pending) {
                    asm volatile("" ::: "memory");
                    if (cur_ready) {
                        issue_masked(base_idx, cur_ready, buf[0]);
                        if (cur_valid == DenseMask)
                            issue_masked(base_idx + WarpsPerBlock, cur_ready, buf[1]);
                    }
                    if constexpr (!PrefetchShared) {
                        if (has_shared && cur_valid == DenseMask) {
                            const auto* local = reinterpret_cast<const uint4*>(p.shared_out) + int64_t(token) * (H / 8);
                            s[1] = isa::load_bulk(local + (warp + WarpsPerBlock) * 32 + lane);
                        }
                    }
                    if (warp == 0) {
                        while (__ballot_sync(0xffffffffu, seen) != 0xffffffffu) {
                            if (!seen)
                                seen = isa::load_bypass(header(p, p.rank).outputs_ready + owner) == epoch;
                            if (__ballot_sync(0xffffffffu, seen) != 0xffffffffu)
                                isa::pause();
                        }
                        asm volatile("" ::: "memory");
                    }
                    __syncthreads();
                    issue_masked(base_idx, pending, buf[0]);
                    if (cur_valid != DenseMask) {
                        #pragma unroll
                        for (int slot = 0; slot < TopK; ++slot)
                            if (!(cur_valid & (1u << slot)))
                                buf[0][slot] = {0u, 0u, 0u, 0u};
                    }
                    if (cur_valid == DenseMask) {
                        issue_masked(base_idx + WarpsPerBlock, pending, buf[1]);
                        #pragma unroll
                        for (int pass = 0; pass < Passes; ++pass) {
                            const int cur = pass & 1;
                            if (pass == 0) {
                                isa::wait_loads(1);
                            } else if (pass + 1 < Passes) {
                                has_shared ? isa::wait_loads(TopK + 1) : isa::wait_loads(TopK);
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
                    continue;
                }
                asm volatile("" ::: "memory");
                issue_loads(base_idx, cur_valid, buf[0], s[0], true);
                if (cur_valid == DenseMask) {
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
            } else {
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
