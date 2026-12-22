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
template <int MTiles>
__device__ __forceinline__ void shared_activation(const Launch& p, const mma::Accumulator (&acc)[MTiles][4],
                                                  int rows, int base, int column, int lane, int row_offset = 0) {
    const float clamp = isa::round_bf16(p.clamp);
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
                    const float s0 = p.silu_table[__float_as_uint(g0) >> 16];
                    const float s1 = p.silu_table[__float_as_uint(g1) >> 16];
                    const uint32_t pair = isa::bf16_pair(s0 * u0, s1 * u1);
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

template <int MTiles>
__device__ __forceinline__ void shared_store(const Launch& p, const mma::Accumulator (&acc)[MTiles][4],
                                             int rows, int base, int column, int lane, int row_offset = 0) {
    #pragma unroll
    for (int m = 0; m < MTiles; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            if (row >= rows)
                continue;
            const float scale = isa::load_bypass(p.shared_mid_sf + base + row);
            uint32_t pairs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int index = (j & 1) * 4 + 2 * r;
                const int col = column * 64 + j * 8 + (lane % 4) * 2;
                const float2 w2sf = *reinterpret_cast<const float2*>(p.shared_w2_sf + col);
                const float lo = acc[m][j / 2].v[index] * scale * w2sf.x;
                const float hi = acc[m][j / 2].v[index + 1] * scale * w2sf.y;
                pairs[j] = isa::bf16_pair(lo, hi);
            }
            auto* dst = reinterpret_cast<uint4*>(p.shared_out);
            dst += int64_t(base + row) * (H / 8) + column * 8 + (lane % 4) * 2;
            const uint4 v0{pairs[0], pairs[1], pairs[2], pairs[3]};
            const uint4 v1{pairs[4], pairs[5], pairs[6], pairs[7]};
            isa::store_bypass(dst, v0);
            isa::store_bypass(dst + 1, v1);
        }
    }
}

template <bool First, class Project>
__device__ __forceinline__ void shared_epilogue(const Launch& p, const typename Project::Result& acc,
                                                int rows, int base, int task) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int logical_column = task + warp / Project::MWarps;
    const int row_offset = (warp % Project::MWarps) * TileM * Project::MPanels;
    if constexpr (First)
        shared_activation<Project::MPanels>(p, acc.block, rows, base, logical_column, lane, row_offset);
    else
        shared_store<Project::MPanels>(p, acc.block, rows, base, logical_column, lane, row_offset);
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

// Each warp owns two gate panels and their matching up panels. Store
// BF16 in the full row pitch until every W1 column has arrived.
template <class Project>
__device__ __forceinline__ void store_gate(const Launch& p, const typename Project::Result& acc,
                                           int rows, int base, int column,
                                           const RowScales<Project::MPanels>& scales) {
    constexpr int Panels = Project::MPanels;
    const float limit = isa::round_bf16(p.clamp);
    static_assert(Project::NPanels == 4);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row_base = warp % Project::MWarps * Panels * TileM;
    const int channel = (column * Project::NWarps + warp / Project::MWarps) * 32;
    // Keep the MMA pair layout. Four neighboring lanes write one
    // contiguous group of eight BF16 channels without a warp transpose.
    auto* out = reinterpret_cast<uint32_t*>(p.mid) + int64_t(base) * (I / 2);
    #pragma unroll
    for (int m = 0; m < Panels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float scale = scales.get(m, r, lane);
            uint32_t pairs[4];
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const auto& gate = acc.block[m][part].v;
                const auto& up = acc.block[m][part + 2].v;
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int idx = 2 * r + 4 * pair;
                    auto activate = [&](int half) {
                        return swiglu(gate[idx + half] * scale, up[idx + half] * scale, limit);
                    };
                    pairs[part * 2 + pair] = isa::bf16_pair(activate(0), activate(1));
                }
            }
            const int row = row_base + m * TileM + lane / 4 + r * 8;
            if (row < rows) {
                auto* dst = out + row * (I / 2) + channel / 2 + lane % 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    isa::store_bypass(dst + j * 4, pairs[j]);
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
    static_assert(Vectors == 16 || Vectors == 32);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp % Project::MWarps;
    const int warp_n = warp / Project::MWarps;
    static_assert(Project::ScratchBytes >= Rows * NTile * sizeof(bf16));
    auto* staging = reinterpret_cast<uint4*>(memory);
    constexpr int Batch = 4;
    constexpr int WarpsPerBlock = Project::Threads / 32;
    auto peer_at = [&](int i) {
        if constexpr (CacheReturnPeers)
            return reinterpret_cast<uint4*>(__shfl_sync(0xffffffffu, peer, i));
        return reinterpret_cast<uint4*>(p.peers[i] + p.return_offset);
    };
    const int rank = isa::first_lane(p.rank);
    const int scalar_column = isa::first_lane(column);
    static_assert(Rows <= WarpsPerBlock * 32);
    auto descriptor_for = [&](int row) {
        return __shfl_sync(0xffffffffu, desc, row / WarpsPerBlock);
    };
    // Overwrite AIU buffers only after their last consumer. Stage full
    // panels locally and restrict the peer scatter to live rows below.
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < Project::MPanels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = (warp_m * Project::MPanels + m) * TileM + lane / 4 + r * 8;
            const auto packed = pack_return_row(acc.block[m], r);
            auto* lane_values = staging + row * Vectors + warp_n * 8 + (lane % 4) * 2;
            lane_values[0] = packed.first;
            lane_values[1] = packed.second;
        }
    }
    __syncthreads();
    if constexpr (Vectors == 16) {
        // A warp handles two BF16 rows. All lanes participate in both
        // shuffles even if the last pair has only one live row.
        constexpr int Step = 2 * WarpsPerBlock;
        const int half = lane / Vectors;
        #pragma unroll 2
        for (int first = 2 * warp; first < live_rows; first += Step) {
            const uint32_t descriptor = __shfl_sync(0xffffffffu, desc, first / Step * 2 + half);
            auto* destination = peer_at(descriptor >> ReturnPeerShift);
            const int64_t slot = descriptor & ReturnSlotMask;
            if (first + half < live_rows)
                isa::store_bypass(destination + slot * (H / 8) + scalar_column * Vectors + lane % Vectors,
                                  staging[first * Vectors + lane]);
        }
        return;
    }
    auto scatter_row = [&](int destination_rank, int64_t slot, uint4 payload) {
        auto* destination = peer_at(destination_rank);
        destination += slot * (H / 8) + scalar_column * Vectors + lane;
        comm::store_peer(destination, payload, destination_rank == rank);
    };
    int row = isa::first_lane(warp);
    for (; row + (Batch - 1) * WarpsPerBlock < live_rows; row += Batch * WarpsPerBlock) {
        uint32_t descriptors[Batch];
        uint4 payloads[Batch];
        #pragma unroll
        for (int i = 0; i < Batch; ++i) {
            const int source_row = row + i * WarpsPerBlock;
            descriptors[i] = descriptor_for(source_row);
            payloads[i] = isa::load_bulk_shared(staging + source_row * Vectors + lane);
        }
        #pragma unroll
        for (int i = 0; i < Batch; ++i)
            scatter_row(descriptors[i] >> ReturnPeerShift,
                        int64_t(descriptors[i] & ReturnSlotMask), payloads[i]);
    }
    for (; row < live_rows; row += WarpsPerBlock) {
        const uint32_t descriptor = descriptor_for(row);
        const uint4 payload = isa::load_bulk_shared(staging + row * Vectors + lane);
        scatter_row(descriptor >> ReturnPeerShift, int64_t(descriptor & ReturnSlotMask), payload);
    }
}

// One warp owns a whole token. Routed rows reuse the first I bytes of
// their BF16 slot. The warp reduction consumes all inputs before any store.
template <bool Shared>
__device__ __forceinline__ void quantize_row(const bf16* input, uint8_t* output, float* sf, bool fast_math = false) {
    constexpr int Vecs = I / 8;
    constexpr int Quads = (Vecs + 31) / 32;
    const int lane = threadIdx.x % 32;
    const auto* src = reinterpret_cast<const uint4*>(input);
    // Keep each BF16 pair packed across the maximum reduction.
    // Expand it again only when the row scale is ready.
    uint4 values[Quads];
    float maximum = 1.e-10f;
    #pragma unroll
    for (int i = 0; i < Quads; ++i) {
        const int idx = i * 32 + lane;
        if (idx >= Vecs)
            continue;
        const uint4 raw = isa::load_bypass(src + idx);
        values[i] = raw;
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float lo = __uint_as_float(w[k] << 16);
            const float hi = __uint_as_float(w[k] & 0xffff0000u);
            maximum = fmaxf(maximum, fmaxf(fabsf(lo), fabsf(hi)));
        }
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask *= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, mask));
    const float scale = Shared ? maximum * (1.f / 448.f)
                               : fast_math ? maximum * __ppu_rcpf(448.f) : maximum / 448.f;
    const float inverse = fast_math ? __ppu_rcpf(scale) : 1.f / scale;
    if (lane == 0)
        isa::store_bypass(sf, scale);
    auto* mid = reinterpret_cast<uint2*>(output);
    #pragma unroll
    for (int i = 0; i < Quads; ++i) {
        const int idx = i * 32 + lane;
        if (idx < Vecs) {
            const uint4 raw = values[i];
            auto pack = [inverse](uint32_t pair) {
                const float lo = __uint_as_float(pair << 16);
                const float hi = __uint_as_float(pair & 0xffff0000u);
                return isa::fp8_pair(lo * inverse, hi * inverse);
            };
            const uint2 out_u2{pack(raw.x) | (pack(raw.y) << 16), pack(raw.z) | (pack(raw.w) << 16)};
            isa::store_bypass(mid + idx, out_u2);
        }
    }
}

// Weight the BF16 returns in top-k order, then round before adding the shared expert.
template <int BlockThreads, bool OneToken>
__device__ __forceinline__ void combine_bulk_role(const Launch& p, uint32_t epoch) {
    if (p.tokens <= 0)
        return;
    constexpr int WarpsPerBlock = BlockThreads / 32;
    constexpr int ChunksPerRow = H / 256;
    static_assert(H % 256 == 0);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int total_chunks = p.tokens * ChunksPerRow;
    const int first_idx = int(blockIdx.x) * WarpsPerBlock + warp;
    if (first_idx >= total_chunks)
        return;
    const int stride = int(gridDim.x) * WarpsPerBlock;

    const auto* local_buf = p.peers[p.rank];
    const auto* ids = reinterpret_cast<const int64_t*>(local_buf + p.id_offset);
    const auto* weights = reinterpret_cast<const float*>(local_buf + p.weight_offset);
    const auto* returns_base = reinterpret_cast<const uint4*>(local_buf + p.return_offset);
    const bool has_shared = (p.shared_x != nullptr);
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
            if (!seen) {
                seen = isa::acquire(header(p, p.rank).outputs_ready + owner) == epoch;
            }
        }
        __syncwarp();
        return valid;
    };

    // When one block handles contiguous chunks of a single token, one
    // warp can acquire its owners on behalf of every warp in the block.
    // A fast warp may start the next token before its peers read the
    // current mask. Alternate slots so the next CTA barrier also protects
    // the previous slot against reuse two iterations later.
    int phase = 0;
    auto get_valid = [&](int idx) -> uint32_t {
        if constexpr (OneToken) {
            static_assert(ChunksPerRow % WarpsPerBlock == 0);
            __shared__ uint32_t masks[2];
            const int slot = phase;
            phase ^= 1;
            if (warp == 0) {
                const auto valid = route_mask(idx);
                if (!lane)
                    masks[slot] = valid;
            }
            __syncthreads();
            return masks[slot];
        } else {
            return route_mask(idx);
        }
    };

    auto issue_loads = [&](int idx, uint32_t valid, uint4 (&dst)[TopK]) {
        const int token = idx / ChunksPerRow;
        const int chunk = idx % ChunksPerRow;
        const int64_t first_route = int64_t(token) * TopK;
        const int64_t chunk_vec_base = int64_t(chunk) * 32;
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
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Adding a dummy +0 would erase routed BF16 negative zeros.
            float lo = acc[2 * i], hi = acc[2 * i + 1];
            if (has_shared) {
                lo = isa::round_bf16(lo) + isa::unpack_bf16(sw[i], 0);
                hi = isa::round_bf16(hi) + isa::unpack_bf16(sw[i], 1);
            }
            pairs[i] = isa::bf16_pair(lo, hi);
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

    uint4 buf[TopK];
    uint4 s0;
    #pragma unroll 1
    for (int cur_idx = first_idx; cur_idx < total_chunks; cur_idx += stride) {
        // Routing weights are local. Fetch them before waiting for peer returns.
        float route_weights[TopK];
        #pragma unroll
        for (int slot = 0; slot < TopK; ++slot)
            route_weights[slot] = weights[int64_t(cur_idx / ChunksPerRow) * TopK + slot];
        if (has_shared) {
            auto* shared = reinterpret_cast<const uint4*>(p.shared_out);
            s0 = isa::load_bulk(shared + int64_t(cur_idx) * 32 + lane);
        } else {
            s0 = {0u, 0u, 0u, 0u};
        }
        const uint32_t cur_valid = get_valid(cur_idx);
        issue_loads(cur_idx, cur_valid, buf);
        isa::wait_loads();
        reduce_and_store(cur_idx, route_weights, cur_valid, buf, s0);
    }
    isa::wait_stores();
}

}  // namespace sp_moe
