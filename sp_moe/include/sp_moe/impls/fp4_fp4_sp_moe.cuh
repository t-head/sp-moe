#pragma once

#include <sp_moe/scheduler/fp4_fp4_sp_moe.cuh>
#include <sp_moe/epilogue/fp4_fp4_sp_moe.cuh>
#include <sp_moe/common/block_mma.cuh>

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace sp_moe {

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
    // On a half-full M128 tile each M warp can drop two M16 panels
    // without changing the tile stride or gate and quantization credits.
    if constexpr (Rows == 128 && Project::MPanels == 4) {
        using Half = mma::DenseProject<64, Project::NWarps * 64, K, Project::Stages, 2>;
        if (rows <= 64)
            return project(static_cast<Half*>(nullptr));
    }
    project(static_cast<Project*>(nullptr));
}

// The sender writes only its own interval in each destination's bank.
// Alternating the banks keeps new route metadata separate from the previous
// iteration until every source (even an empty one) has advanced.
__device__ __forceinline__ uint32_t* route_bank(const Launch& p, int dest, int source, uint32_t epoch) {
    auto* ptr = reinterpret_cast<uint32_t*>(p.peers[dest] + p.options.routes_offset);
    const int words = 2 * (Experts / p.ranks) + p.capacity * TopK;
    return ptr + (int64_t(epoch & 1u) * p.ranks + source) * words;
}

// One warp packs 256 BF16 values. H is a multiple of 512, so no
// partial warp can reach the K32 maximum reduction.
__device__ __forceinline__ void pack_input(const uint4* input, uint32_t* x, uint8_t* sf_out,
                                            uint32_t stripe) {
    const int lane = threadIdx.x % 32;
    const int64_t i = int64_t(stripe) * 32 + lane;
    const uint4 v = input[i];
    const uint32_t pairs[] = {v.x, v.y, v.z, v.w};
    uint32_t peak = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        peak = max(peak, max(pairs[j] & 0x7fffu, (pairs[j] >> 16) & 0x7fffu));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 1, 4));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 4));
    // Round both the reciprocal and the product to BF16 before UE8M0 ceil.
    const float sf = isa::round_bf16(__uint_as_float(peak << 16) * isa::round_bf16(1.f / 6.f));
    const uint32_t exp = ((__float_as_uint(sf) >> 16) + 127) >> 7;
    const float inv = __uint_as_float((254u - exp) << 23);
    uint32_t packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float lo = isa::unpack_bf16(pairs[j], 0) * inv;
        const float hi = isa::unpack_bf16(pairs[j], 1) * inv;
        packed |= uint32_t(isa::fp4_pair(lo, hi)) << (8 * j);
    }
    isa::store_bypass(x + i, packed);
    if (!(lane % 4))
        isa::store_bypass(sf_out + i / 4, uint8_t(exp));
}

__device__ __forceinline__ uint32_t quant_linear_u4(uint4 v, uint32_t& exp_out) {
    const uint32_t pairs[] = {v.x, v.y, v.z, v.w};
    uint32_t peak = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        peak = max(peak, max(pairs[j] & 0x7fffu, (pairs[j] >> 16) & 0x7fffu));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 1, 4));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 4));
    const float sf = isa::round_bf16(__uint_as_float(peak << 16) * isa::round_bf16(1.f / 6.f));
    const uint32_t exp = ((__float_as_uint(sf) >> 16) + 127) >> 7;
    exp_out = exp;
    const float inv = __uint_as_float((254u - exp) << 23);
    uint32_t packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float lo = isa::unpack_bf16(pairs[j], 0) * inv;
        const float hi = isa::unpack_bf16(pairs[j], 1) * inv;
        packed |= uint32_t(isa::fp4_pair(lo, hi)) << (8 * j);
    }
    return packed;
}

// Compact routing does not use the general per-expert count buffer.
// Dispatch and waiting routed CTAs claim disjoint batches. Only finished
// stripes count toward publication, independent of how many CTAs run.
__device__ __noinline__ void pack_batches(const uint4* input, uint32_t* x, uint8_t* sf, uint32_t stripes,
                                         uint32_t* counts) {
    constexpr uint32_t Passes = 2;
    const uint32_t warps = blockDim.x / 32;
    const uint32_t batch = warps * Passes;
    __shared__ uint32_t claim;
    uint32_t completed = 0;
    for (;;) {
        if (!threadIdx.x)
            claim = atomicAdd(counts, batch);
        isa::sync_tsm();
        const uint32_t first = claim;
        if (first >= stripes)
            break;
        #pragma unroll
        for (uint32_t j = 0; j < Passes; ++j) {
            const uint32_t i = first + j * warps + threadIdx.x / 32;
            if (i < stripes)
                pack_input(input, x, sf, i);
        }
        completed += min(batch, stripes - first);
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
    pack_batches(reinterpret_cast<const uint4*>(p.input), reinterpret_cast<uint32_t*>(local + p.x_offset),
                 local + p.sf_offset, uint32_t(p.tokens) * (H / 256), p.route_counts);
}

// Give compute_mask's pack_input_kernel a short head start while keeping
// publication deadlock-free even if compute_mask is temporarily saturated.
__device__ __forceinline__ bool wait_external_pack(const Launch& p, int t) {
    __shared__ uint32_t pack_done;
    if (!t) {
        const uint32_t expected = uint32_t(p.tokens) * (H / 256);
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

// The low three arrival bits identify the epoch. In the remaining 29
// bits an inline packet holds a five-bit count and up to 24 descriptor
// bits. The two high bits set together mark a count-only list. That
// leaves 27 bits, enough for all 2^26 possible slots of one sender.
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
            // Warp zero partitions up to 16 routes into inline entries and spills.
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
            // EP64 has a second warp of publishers consuming the first warp's entries.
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
            // Overlap the next ID load with this route's atomic and peer store.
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
        // Prepare any remaining work here as well. Publication never
        // depends on another CTA starting, even with a single dispatch CU.
        if (p.input) {
            if (!SkipLargePack || p.tokens < 64 || !wait_external_pack(p, t))
                prepare_input(p);
            if (!t) {
                const uint32_t expected = uint32_t(p.tokens) * (H / 256);
                while (isa::load_bypass(p.route_counts + 1) != expected)
                    isa::pause();
                asm volatile("" ::: "memory");
            }
            __syncthreads();
        }
        // Every source publishes once, even when empty. The previous word
        // in this bank is two epochs old (four on wrap), so its tag differs.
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

// Dispatch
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
    // Zero is the unpublished sentinel. Keep the bank alternating at wrap.
    return previous == 0xffffffffu ? 2u : previous + 1u;
}

// Only dispatch CTAs participate. The launch caps this grid at one block
// per guaranteed live CU in its own partition, including partially fused CEs.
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

// Each sender owns a compact list for each peer. A peer publication covers
// every expert, including zero counts. No remote rank reads our top-k IDs.
__device__ __forceinline__ void publish_routes(const Launch& p, Queues& q, uint32_t epoch) {
    const int local = Experts / p.ranks;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    const int n = p.tokens * TopK;
    auto* counts = p.route_counts;
    auto* starts = counts + Experts;
    if (p.input) {
        auto* src = p.peers[p.rank];
        for (uint32_t i = tid / 32; i < uint32_t(p.tokens) * (H / 256); i += step / 32)
            pack_input(reinterpret_cast<const uint4*>(p.input), reinterpret_cast<uint32_t*>(src + p.x_offset),
                       src + p.sf_offset, i);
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
    // Acquire all sends before touching either the local counts or single-
    // buffered returns. This orders the previous decode's combine reads.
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

// Only the M16 grid uses 256 dispatch threads. Its shortest queues
// read return_rows directly when all tiles fit in the ring.
template <int Threads>
__device__ __forceinline__ bool light_pull(int tiles, int total) {
    constexpr int Warps = Threads / 32;
    return Threads == 256 && tiles <= 2 * Warps && total <= tiles * (Warps * 3 / 4);
}

// Send one packed (expert, slot) descriptor per live route.
// The sender owns a disjoint interval in each alternating bank. The first
// resident CTA to claim this epoch publishes routing metadata for all pulls.
template <int Rows, int DispatchThreads, ExpertOrder Order, int Groups>
__device__ __forceinline__ void compact_routes(const Launch& p, Queues& q) {
    constexpr int Local = CompactExperts, Peers = CompactRanks;
    constexpr bool PerWarpHist = (Peers * Local <= 512 && Local <= 64 && DispatchThreads == 512);
    const int t = threadIdx.x;
    // Initialize the exchange counters at the same barrier as the election.
    __shared__ uint32_t owner_epoch, sent[Peers];
    __shared__ uint32_t count[Local], cursor[Local], base[Local], starts[Local];
    __shared__ uint32_t split_meta[Rows == 160 ? Local : 1];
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
        // All CTAs participate once, even those that skip the pull. The
        // first resident CTA wins and the last arrival resets the counter
        // for the next launch, whose grid size may differ.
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
    // Cache up to twelve routes per lane on 512t M160 (covers T=1024 EP8 without double route reads).
    constexpr int CacheEntries = (Rows == 160 && DispatchThreads == 512) ? 12 : Rows >= 48 ? 4 : 1;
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
    // One warp can scan up to 32 owners. Only the two-warp case needs
    // a CTA barrier to join the prefixes before writing tile metadata.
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
            // Start long experts early when there are several waves of work.
            // Dispatch rows and GEMM tickets use the same stable permutation.
            constexpr bool long_queue = Order == ExpertOrder::LongFirst;
            if (t < 32 && (long_queue || peak <= Rows)) {
                uint32_t before = 0, offset = 0;
                // Row and tile prefixes differ when one expert spans multiple slots.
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
        if constexpr (Rows == 160) {
            const int nt = (rows + 159) / 160;
            const int n128 = min(nt, (nt * 160 - rows) / 32);
            const int n160 = nt - n128;
            const int split = n160 * 160;
            split_meta[t] = uint32_t(n160);
            for (int ti = 0; ti < nt; ++ti) {
                const int idx = tiles + ti;
                isa::store_bypass(&p.tiles[idx].expert, t);
                const int live = ti < n160 ? min(160, rows - ti * 160) : min(128, rows - split - (ti - n160) * 128);
                isa::store_bypass(&p.tiles[idx].rows, live);
                if (idx < p.options.ring_rows / Rows) {
                    isa::store_bypass(p.tile_ready + idx, 0u);
                    isa::store_bypass(p.options.retired + 2 * idx, 0u);
                    isa::store_bypass(p.options.retired + 2 * idx + 1, 0u);
                    for (int w = 0; w < MaskWords; ++w)
                        isa::store_bypass(p.finished_first + idx * MaskWords + w, 0u);
                }
            }
        } else {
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
    }
    __syncthreads();
    // The tile queue pulls directly from return_rows. Only the row
    // queue, including ring reuse, needs a second index of live routes.
    const int tiles = sum(1);
    const int total = sum(0);
    const bool need_index = tiles > p.options.ring_rows / Rows ||
                            (!Groups && !light_pull<DispatchThreads>(tiles, total));
    auto scatter = [&](uint32_t entry, int row) {
        const int e = entry >> ReturnPeerShift;
        int dest;
        bool last;
        if constexpr (Rows == 160) {
            const int n160 = int(split_meta[e]);
            const int split = n160 * 160;
            if (row < split) {
                const int tl = int((uint64_t(uint32_t(row)) * 0xcccccccdULL) >> 39);
                const int rl = row - tl * 160;
                dest = (base[e] + tl) * 160 + rl;
                last = rl == 159 || row + 1 == int(count[e]);
            } else {
                const int rem = row - split;
                const int tl = n160 + (rem >> 7);
                const int rl = rem & 127;
                dest = (base[e] + tl) * 160 + rl;
                last = rl == 127 || row + 1 == int(count[e]);
            }
        } else {
            const int first = first_tile_rows<Rows>(count[e], tiles);
            dest = base[e] * Rows + row + (row >= first ? Rows - first : 0);
            last = row + 1 == count[e] || row + 1 == first;
        }
        if (need_index) {
            // Keep the complete return descriptor and the padded row.
            // Bit 31 is free because the workspace validates signed row indices.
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

// Each warp moves one MXFP4 row and its K32 scales. Its caller owns
// publication so several warps can share a single release operation.
template <int Rows>
__device__ __forceinline__ void pull_row(const Launch& p, int slot, int r, int block,
                                         int src, int j, bool compact) {
    const int lane = threadIdx.x % 32;
    const int dest = slot * Rows + r;
    const auto* peer = p.peers[src];
    const int token = j / TopK;
    constexpr int Vectors = H / 32, Pairs = H / 64;
    const auto* x = reinterpret_cast<const uint4*>(peer + p.x_offset) + int64_t(token) * Vectors;
    auto* out = reinterpret_cast<uint4*>(p.grouped_x) + int64_t(dest) * Vectors;
    const auto* sf = reinterpret_cast<const uint32_t*>(peer + p.sf_offset) + int64_t(token) * (H / 128);
    auto* out_sf = reinterpret_cast<uint16_t*>(p.grouped_sf) + int64_t(slot * Rows) * Pairs + r;
    // Keep the scale loads in flight during the ICN transfer.
    uint32_t scale_words[(H / 128 + 31) / 32];
    #pragma unroll
    for (int k = 0; k < (H / 128 + 31) / 32; ++k)
        if (k * 32 + lane < H / 128)
            scale_words[k] = isa::load_bypass(sf + k * 32 + lane);
    uint4 data[(Vectors + 31) / 32];
    #pragma unroll
    for (int k = 0; k < (Vectors + 31) / 32; ++k)
        if (k * 32 + lane < Vectors) {
            if constexpr (CompactDecode) {
                const auto* ptr = x + k * 32 + lane;
                data[k] = comm::load_peer(ptr, isa::first_lane(src) == p.rank);
            } else {
                data[k] = isa::load_bypass(x + k * 32 + lane);
            }
        }
    #pragma unroll
    for (int k = 0; k < (H / 128 + 31) / 32; ++k) {
        const int pair = k * 32 + lane;
        if (pair < H / 128) {
            const uint32_t value = scale_words[k];
            isa::store_bypass(out_sf + (2 * pair) * Rows, uint16_t(value));
            isa::store_bypass(out_sf + (2 * pair + 1) * Rows, uint16_t(value >> 16));
        }
    }
    if (lane == 0 && !compact)
        isa::store_bypass(p.return_rows + block * Rows + r, encode_return_row(src, j));
    #pragma unroll
    for (int k = 0; k < (Vectors + 31) / 32; ++k)
        if (k * 32 + lane < Vectors) {
            if constexpr (CompactDecode)
                isa::store_bulk(out + k * 32 + lane, data[k]);
            else
                isa::store_bypass(out + k * 32 + lane, data[k]);
        }
}

// Sticky across launches: a live pull observed a completed W1 tile in
// this launch. A clear bit does not rule out overlap with unfinished W1.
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

// The compact exchange has already written every live row's return
// descriptor. Reuse it for the pull instead of decoding the route twice.
// Each CTA copies interleaved stripes of one tile.
template <int Rows, int Threads, int Groups>
__device__ __forceinline__ void pull_tiles(const Launch& p, Queues& q, int tiles, int blocks) {
    static_assert(Groups > 0 && Groups <= Rows);
    constexpr int Warps = Threads / 32;
    constexpr bool CoalesceScales = (Threads == 512) && (Rows % (Warps * Groups) == 0) && (H % 128 == 0);
    constexpr int ScaleBanks = (CoalesceScales && Rows > Warps * Groups) ? 2 : 1;
    __shared__ int job;
    __shared__ __align__(16) uint16_t sf_tsm[ScaleBanks][CoalesceScales ? (H / 64) : 1][CoalesceScales ? Warps : 1];
    const int warp = int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) % 32;
    // Single-exit while loop avoids LLVM -ppu-simt-branch=false hoisting
    // threadIdx.x == 0 across an early-return loop latch.
    const int limit = tiles * Groups;
    int ticket = int(blockIdx.x);
    if constexpr (Groups > 1) {
        if (!threadIdx.x)
            job = int(atomicAdd(&q.pull, 1u));
        isa::sync_tsm();
        ticket = job;
    }
    while (ticket < limit) {
        const int tile = ticket / Groups;
        const int rows = isa::load_bypass(&p.tiles[tile].rows);
        const int group = ticket % Groups;
        const int base0 = group * Warps;
        if (base0 < rows) {
            const int first = base0 + warp;
            if constexpr (CoalesceScales) {
                constexpr int Vectors = H / 32, Pairs = H / 64;
                int bank = 0;
                for (int base_row = base0; base_row < rows; base_row += Warps * Groups, bank ^= (ScaleBanks - 1)) {
                    const int row = base_row + warp;
                    if (row < rows) {
                        const uint32_t desc = isa::load_bypass(p.return_rows + tile * Rows + row);
                        const int src = desc >> ReturnPeerShift;
                        const int token = int(desc & ReturnSlotMask) / TopK;
                        const auto* peer = p.peers[src];
                        const auto* x = reinterpret_cast<const uint4*>(peer + p.x_offset) + int64_t(token) * Vectors;
                        auto* out = reinterpret_cast<uint4*>(p.grouped_x) + int64_t(tile * Rows + row) * Vectors;
                        const auto* sf = reinterpret_cast<const uint32_t*>(peer + p.sf_offset) + int64_t(token) * (H / 128);
                        uint32_t scale_words[(H / 128 + 31) / 32];
                        #pragma unroll
                        for (int k = 0; k < (H / 128 + 31) / 32; ++k)
                            if (k * 32 + lane < H / 128)
                                scale_words[k] = isa::load_bypass(sf + k * 32 + lane);
                        uint4 data[(Vectors + 31) / 32];
                        #pragma unroll
                        for (int k = 0; k < (Vectors + 31) / 32; ++k)
                            if (k * 32 + lane < Vectors) {
                                const auto* ptr = x + k * 32 + lane;
                                data[k] = comm::load_peer(ptr, isa::first_lane(src) == p.rank);
                            }
                        #pragma unroll
                        for (int k = 0; k < (H / 128 + 31) / 32; ++k) {
                            const int pair = k * 32 + lane;
                            if (pair < H / 128) {
                                const uint32_t value = scale_words[k];
                                sf_tsm[bank][2 * pair][warp] = uint16_t(value);
                                sf_tsm[bank][2 * pair + 1][warp] = uint16_t(value >> 16);
                            }
                        }
                        #pragma unroll
                        for (int k = 0; k < (Vectors + 31) / 32; ++k)
                            if (k * 32 + lane < Vectors)
                                isa::store_bulk(out + k * 32 + lane, data[k]);
                    }
                    isa::sync_tsm();
                    for (int idx_s = int(threadIdx.x); idx_s < Pairs * 2; idx_s += Threads) {
                        const int pair = idx_s >> 1;
                        const int half = idx_s & 1;
                        const uint4 v = reinterpret_cast<const uint4*>(sf_tsm[bank][pair])[half];
                        auto* out_sf = reinterpret_cast<uint4*>(
                            reinterpret_cast<uint16_t*>(p.grouped_sf) + int64_t(tile * Rows) * Pairs +
                            int64_t(pair) * Rows + base_row);
                        isa::store_bypass(out_sf + half, v);
                    }
                }
            } else {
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
        // Even empty stripes publish. Give the first groups one extra
        // credit when Rows is not divisible by Groups so the sum is Rows.
        int credit = Rows / Groups;
        if constexpr (Rows % Groups != 0)
            credit += group < Rows % Groups;
        if constexpr (Groups > 1) {
            if (!threadIdx.x) {
                publish_pull<false>(p, q, tile, credit, base0 < rows);
                job = int(atomicAdd(&q.pull, 1u));
            }
            isa::sync_tsm();
            ticket = job;
        } else {
            if (!threadIdx.x)
                publish_pull<true>(p, q, tile, credit, base0 < rows);
            ticket += blocks;
        }
    }
}

// The row queue credits any padding to the final live row. Both queues
// release W1 only after the corresponding stores have drained.
template <int Height, int DispatchThreads = dispatch_threads<Height>, ExpertOrder Order = ExpertOrder::Natural>
__global__ __launch_bounds__(DispatchThreads, DispatchThreads == 512 ? ((Height >= 96 && CanOrderExperts) ? 4 : 3) : 1) void dispatch(Launch p, int blocks) {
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
        // Local decode length can underestimate incoming work. Keep the
        // sparse grid until the average live tile exceeds one M16 panel.
        if (int64_t(total) > int64_t(tiles) * Height)
            blocks = gridDim.x;
        if (int(blockIdx.x) >= blocks)
            return;
        if (compact && tiles <= ring && light_pull<DispatchThreads>(tiles, total))
            return pull_tiles<Rows, DispatchThreads, 1>(p, q, tiles, blocks);
    }
    if constexpr (CompactDecode && Groups != 0) {
        // On a wrap the row-based path below waits for the previous
        // generation to retire before overwriting dispatch storage.
        if (compact && tiles <= ring)
            return pull_tiles<Rows, DispatchThreads, Groups>(p, q, tiles, blocks);
    }
    const auto* ends = expert_ends(p);
    int e = 0;
    // During ring reuse, a late CTA must not own an earlier row while
    // resident warps wait for that slot to retire. Claim in order on
    // wrap, as in the ordered expert queue.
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

// Use a full M96 activation panel for compact queues with 9 to 32 local experts.
constexpr bool MediumExperts = SP_MOE_RANKS == CompactRanks && CanOrderExperts && !FewExperts;
// With all top-k routes valid, 128 outgoing tokens imply at least 64
// estimated rows per expert. Actual incoming counts can be skewed.
constexpr bool DenseM96 = MediumExperts && CompactExperts <= 2 * TopK;
// SE-capable workspaces keep the original M96 load issuers and W2 mapping.
constexpr bool SplitM96 = SP_MOE_SPLIT_M96;
static_assert(!SplitM96 || MediumExperts);

namespace mma {

template <int M, int N, int KBytes, int ChunkBytes, int StageCount, int RowPanels, int ScaleStride = M,
          bool SplitN = false, int ActivationSteps = 1, bool CompactOnly = false>
struct FP4Project : BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels> {
    using Shape = BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels>;
    using Result = typename Shape::Result;
    using Atom = MmaAtom<true, false>;

    // With dedicated loads, one warp issues A and its scales and one
    // warp per N128 issues B. Only the leading warps own accumulators.
    static constexpr bool DedicatedLoads = M == 144;
    static_assert(!DedicatedLoads || N == 128);
    static constexpr int ComputeWarps = Shape::Threads / 32;
    static constexpr int LoadWarps = DedicatedLoads ? 1 + Shape::NWarps / 2 : 0;
    static constexpr int Threads = Shape::Threads + LoadWarps * 32;
    static constexpr bool SplitColumns = SplitN;
    static_assert(!SplitN || (Shape::MWarps == 2 && N == 256));
    static constexpr int Slices = Shape::Chunk / Atom::KBytes;
    // Adjacent K steps can share one wider activation and scale load.
    // Keep the weight packets and their pipeline slots independent.
    static constexpr int ABytes = Shape::Chunk * ActivationSteps;
    static_assert(Shape::KGroups % ActivationSteps == 0 && ABytes <= 128);
    template <bool Compact>
    static constexpr int WeightCopyWidth =
        M >= 32 && Shape::NWarps >= 4 && Shape::Chunk == 64 ? 64 : copy_width<2 * Slices * MXWeightWords<Compact>>;
    struct alignas(128) Stage {
        uint8_t a[M * ABytes];
        uint4 packets[Shape::NWarps * Slices * MXWeightWords<CompactOnly>];
        uint16_t sa[ActivationSteps * Slices * M];
    };
    // A three-stage pipeline issues k+2 before computing k. Two pairs
    // of A tiles suffice, but all three weight slots must remain live.
    static_assert(ActivationSteps == 1 || (ActivationSteps == 2 && Shape::Stages == 3));
    struct PairedStorage {
        Stage pairs[2];
        decltype(Stage::packets) third;
    };
    using Storage = std::conditional_t<ActivationSteps == 1, Stage[Shape::Stages], PairedStorage>;
    static constexpr int ScratchBytes = sizeof(Storage);

    template <bool StageReady, int CycleCount, bool First, bool Compact, int GateN = N, bool PreloadedWeights = false>
    __device__ __forceinline__ static Result run(const uint8_t* a, const uint16_t* sa, const uint4* b,
                                                int rows, Storage* storage, const uint32_t* ready_columns,
                                                uint32_t ready_epoch, uint32_t origin) {
        static_assert(!CompactOnly || Compact);
        constexpr int weight_words = MXWeightWords<Compact>;
        using Activation = copy::ActivationCopy<M, ABytes, KBytes, ScaleStride, true, Shape::KGroups / ActivationSteps>;
        auto slot_for = [&](int k) -> Stage& {
            if constexpr (ActivationSteps == 1)
                return (*storage)[k % Shape::Stages];
            else
                return storage->pairs[(k / 2) % 2];
        };
        auto weights_for = [&](int k) -> uint4* {
            if constexpr (ActivationSteps == 1)
                return slot_for(k).packets;
            else
                return k % 3 == 2 ? storage->third : storage->pairs[k % 3].packets;
        };
        const int warp = int(isa::first_lane(threadIdx.x / 32));
        const int warp_m = warp % Shape::MWarps;
        const int warp_n = warp / Shape::MWarps;
        // Each group of four lanes supplies the scales for four N16
        // panels. Move the selected pair into selectors 0 and 1.
        const int first_n = SplitN ? warp_m * 2 : 0;
        const int lane = threadIdx.x % 32;

        a = uniform_address(a);
        b = uniform_address(b);
        rows = isa::first_lane(rows);
        sa = uniform_address(sa);
        uint32_t observed = 0;
        auto issue_weights = [&](uint4* dst_packets, int k, int issuer) {
            constexpr int words = 2 * Slices * weight_words;
            if (issuer > 0 && issuer <= Shape::NWarps / 2) {
                constexpr int width = WeightCopyWidth<Compact>;
                copy::WeightCopy<words, Shape::KGroups, width, true>::issue(dst_packets, b, issuer - 1, k);
            }
        };
        auto issue = [&](int k, Stage& stage, auto is_prolog) {
            constexpr bool Prolog = decltype(is_prolog)::value;
            // Load weights independently of the activation warp's readiness check.
            // On the tall SE schedule, rotate M64/M96 W2 loads only. W1 can also use M64.
            constexpr bool tall = ScaleStride == 192 && TallRoutedGate && !DeepPipeline;
            constexpr bool rotate = tall && !First && (M == 64 || M == 96);
            const int issuer = DedicatedLoads ? warp - ComputeWarps :
                               rotate ? (warp + 2) % ComputeWarps : warp;
            constexpr bool SkipW = Prolog && PreloadedWeights && !StageReady && !DedicatedLoads && ActivationSteps == 1;
            if constexpr (!SkipW)
                issue_weights(weights_for(k), k, issuer);
            if constexpr (StageReady || First || M < 96)
                isa::schedule_boundary();
            if (issuer == 0) {
                if constexpr (StageReady) {
                    // N512 publishes two K128 fragments per bit. Narrower gate
                    // CTAs publish one or more bits for each activation load.
                    static_assert(GateN == 128 || GateN == 256 || GateN == 512);
                    constexpr int parts = GateN == 512 ? 1 : (256 / GateN) * (Shape::Chunk / 64);
                    static_assert(32 % parts == 0);
                    const int offset = k * (Shape::Chunk / 64) * 256 / GateN;
                    const uint32_t bits = ((1u << parts) - 1u) << (offset & 31);
                    if (Shape::KGroups * parts > 32 && (offset & 31) == 0)
                        observed = 0;
                    const uint32_t flip = -(ready_epoch & 1u);
                    if ((observed & bits) != bits) {
                        const uint32_t* word = ready_columns + offset / 32;
                        while (((isa::load_bypass(word) ^ flip) & bits) != bits)
                            isa::pause();
                        // Reuse all flags from the acquired snapshot until
                        // a missing K fragment or a word boundary is reached.
                        // Read via the bypass path before the acquire fence.
                        observed = isa::load_bypass(word) ^ flip;
                        __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    }
                } else if constexpr (First) {
                    if (k == 0)
                        wait_tile<false>(ready_columns, ready_epoch);
                }
                // Start M144 W1 rows before their scales in the same copy group.
                constexpr bool RowsFirst = tall && DedicatedLoads;
                static_assert(!RowsFirst || (First && ActivationSteps == 1));
                if (k % ActivationSteps == 0)
                    Activation::template issue<RowsFirst>(stage, a, sa, rows, k / ActivationSteps);
            }
            if constexpr (SkipW) {
                if (!(issuer > 0 && issuer <= Shape::NWarps / 2))
                    isa::commit_group();
            } else {
                isa::commit_group();
            }
        };
        Result result{};
        constexpr int Ahead = Shape::Stages - 1;
        static_assert(Ahead >= 1 && Ahead <= Shape::KGroups);
        if constexpr (!SplitN && (RowPanels >= 5 || (M == 128 && ScaleStride == 160 && RowPanels == 4) ||
                                  (M == 96 && ScaleStride == 96 && RowPanels == 3)) && ActivationSteps == 1) {
            constexpr uint32_t StageBytes = sizeof(Stage);
            auto* storage_u8 = reinterpret_cast<uint8_t*>(storage);
            auto issue_at = [&](int k, uint32_t stage_b, auto wait_first, auto is_prolog) {
                constexpr bool SkipW = decltype(is_prolog)::value && PreloadedWeights && !StageReady;
                auto& stage = *reinterpret_cast<Stage*>(storage_u8 + stage_b);
                if constexpr (!SkipW)
                    issue_weights(stage.packets, k, warp);
                if constexpr (StageReady || decltype(wait_first)::value)
                    isa::schedule_boundary();
                if (warp == 0) {
                    if constexpr (StageReady) {
                        static_assert(GateN == 128 || GateN == 256 || GateN == 512);
                        constexpr int parts = GateN == 512 ? 1 : (256 / GateN) * (Shape::Chunk / 64);
                        static_assert(32 % parts == 0);
                        const int offset = k * (Shape::Chunk / 64) * 256 / GateN;
                        const uint32_t bits = ((1u << parts) - 1u) << (offset & 31);
                        if (Shape::KGroups * parts > 32 && (offset & 31) == 0)
                            observed = 0;
                        const uint32_t flip = -(ready_epoch & 1u);
                        if ((observed & bits) != bits) {
                            const uint32_t* word = ready_columns + offset / 32;
                            while (((isa::load_bypass(word) ^ flip) & bits) != bits)
                                isa::pause();
                            observed = isa::load_bypass(word) ^ flip;
                            __atomic_thread_fence(__ATOMIC_ACQUIRE);
                        }
                    } else if constexpr (decltype(wait_first)::value) {
                        wait_tile<false>(ready_columns, ready_epoch);
                    }
                    Activation::issue(stage, a, sa, rows, k);
                }
                if constexpr (SkipW) {
                    if (!(warp > 0 && warp <= Shape::NWarps / 2))
                        isa::commit_group();
                } else {
                    isa::commit_group();
                }
            };
            issue_at(0, 0u, std::bool_constant<First>{}, std::true_type{});
            #pragma unroll
            for (int k = 1; k < Ahead; ++k)
                issue_at(k, uint32_t(k) * StageBytes, std::false_type{}, std::true_type{});
            const uint32_t storage_base = isa::first_lane(uint32_t(__cvta_generic_to_shared(&(*storage)[0].a[0])));
            const uint32_t a_base16 = isa::first_lane((storage_base + uint32_t(warp_m * RowPanels * 16 * ABytes)) >> 4);
            const int sp = (lane >> 1) & 3;
            const uint32_t sa_base0 = uint32_t(__cvta_generic_to_shared(&(*storage)[0].sa[0])) +
                uint32_t(((warp_m * RowPanels + (sp < RowPanels ? sp : 0)) * 16 + (lane & 1) * 8) * sizeof(uint16_t));
            const int hp = sp + 4 < RowPanels ? sp + 4 : 4;
            const uint32_t sa_hi0 = RowPanels > 4
                ? uint32_t(__cvta_generic_to_shared(&(*storage)[0].sa[0])) +
                  uint32_t(((warp_m * RowPanels + hp) * 16 + (lane & 1) * 8) * sizeof(uint16_t))
                : 0u;
            const auto* pair_base0 = reinterpret_cast<const uint8_t*>((*storage)[0].packets + (warp_n / 2) * 2 * Slices * weight_words);
            auto compute_at = [&](uint32_t sb) {
                const auto* pair_base = reinterpret_cast<const uint4*>(pair_base0 + sb);
                const uint32_t a_k16 = isa::first_lane(a_base16 + (sb >> 4));
                #pragma unroll
                for (int half = 0; half < Slices / 2; ++half) {
                    const auto* packet = pair_base + half * 4 * weight_words;
                    uint32_t csf = 0;
                    if constexpr (Compact)
                        csf = reinterpret_cast<const uint32_t*>(packet + 4 * Shape::BWords)[lane];
                    if constexpr (Compact && Shape::NPanels == 4) {
                        const int slice0 = half * 2;
                        const int slice1 = half * 2 + 1;
                        const int ws0 = (warp_n % 2) * 2;
                        const uint32_t bsf0 = ((csf >> (2 * ws0)) & 0x03030303u) + origin;
                        const uint32_t bsf1 = ((csf >> (2 * (ws0 + 1))) & 0x03030303u) + origin;
                        const uint32_t sa_off0 = sb + uint32_t(slice0 * M * sizeof(uint16_t));
                        const uint32_t asf0 = isa::load_transposed_b16_addr(sa_base0 + sa_off0);
                        uint32_t asf0_hi = 0u;
                        if constexpr (RowPanels > 4)
                            asf0_hi = isa::load_transposed_b16_addr(sa_hi0 + sa_off0);
                        const uint32_t a_sl0 = a_k16 + uint32_t((slice0 * 32) >> 4);
                        uint4 av[RowPanels];
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            av[m] = isa::matrix_fragment_addr16<ABytes>(a_sl0 + uint32_t(m * 16 * ABytes / 16));
                        const auto* bp0 = packet + ws0 * Shape::BWords + lane;
                        const auto* bp1 = bp0 + Shape::BWords;
                        uint4 bv0 = bp0[0];
                        uint4 bv1 = bp0[32];
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][0], av[m], bv0, m < 4 ? asf0 : asf0_hi, bsf0, m & 3, 0);
                        bv0 = bp0[64];
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][1], av[m], bv1, m < 4 ? asf0 : asf0_hi, bsf0, m & 3, 1);
                        bv1 = bp0[96];
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][2], av[m], bv0, m < 4 ? asf0 : asf0_hi, bsf0, m & 3, 2);
                        // Prefetch second slice's first B fragment and A scales during n=3 FMAs.
                        bv0 = bp1[0];
                        const uint32_t sa_off1 = sb + uint32_t(slice1 * M * sizeof(uint16_t));
                        const uint32_t asf1 = isa::load_transposed_b16_addr(sa_base0 + sa_off1);
                        uint32_t asf1_hi = 0u;
                        if constexpr (RowPanels > 4)
                            asf1_hi = isa::load_transposed_b16_addr(sa_hi0 + sa_off1);
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][3], av[m], bv1, m < 4 ? asf0 : asf0_hi, bsf0, m & 3, 3);
                        const uint32_t a_sl1 = a_k16 + uint32_t((slice1 * 32) >> 4);
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            av[m] = isa::matrix_fragment_addr16<ABytes>(a_sl1 + uint32_t(m * 16 * ABytes / 16));
                        bv1 = bp1[32];
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][0], av[m], bv0, m < 4 ? asf1 : asf1_hi, bsf1, m & 3, 0);
                        bv0 = bp1[64];
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][1], av[m], bv1, m < 4 ? asf1 : asf1_hi, bsf1, m & 3, 1);
                        bv1 = bp1[96];
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][2], av[m], bv0, m < 4 ? asf1 : asf1_hi, bsf1, m & 3, 2);
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][3], av[m], bv1, m < 4 ? asf1 : asf1_hi, bsf1, m & 3, 3);
                    } else {
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int slice = half * 2 + s;
                        const uint32_t sa_off = sb + uint32_t(slice * M * sizeof(uint16_t));
                        const uint32_t asf = isa::load_transposed_b16_addr(sa_base0 + sa_off);
                        uint32_t asf_hi = 0u;
                        if constexpr (RowPanels > 4)
                            asf_hi = isa::load_transposed_b16_addr(sa_hi0 + sa_off);
                        const uint32_t a_sl16 = a_k16 + uint32_t((slice * 32) >> 4);
                        uint4 av[RowPanels];
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            av[m] = isa::matrix_fragment_addr16<ABytes>(a_sl16 + uint32_t(m * 16 * ABytes / 16));
                        const int weight_step = (warp_n % 2) * 2 + s;
                        uint32_t bsf = 0;
                        if constexpr (Compact) {
                            bsf = ((csf >> (2 * weight_step)) & 0x03030303u) + origin;
                        } else {
                            const auto* sf = reinterpret_cast<const uint32_t*>(packet + 4 * Shape::BWords);
                            bsf = sf[weight_step * 32 + lane];
                        }
                        if constexpr (Shape::NPanels == 4) {
                            const auto* bp = packet + weight_step * Shape::BWords + lane;
                            uint4 bv0 = bp[0];
                            uint4 bv1 = bp[32];
                            isa::schedule_boundary();
                            #pragma unroll
                            for (int m = 0; m < RowPanels; ++m)
                                Atom::fma(result.block[m][0], av[m], bv0, m < 4 ? asf : asf_hi, bsf, m & 3, 0);
                            bv0 = bp[64];
                            isa::schedule_boundary();
                            #pragma unroll
                            for (int m = 0; m < RowPanels; ++m)
                                Atom::fma(result.block[m][1], av[m], bv1, m < 4 ? asf : asf_hi, bsf, m & 3, 1);
                            bv1 = bp[96];
                            isa::schedule_boundary();
                            #pragma unroll
                            for (int m = 0; m < RowPanels; ++m)
                                Atom::fma(result.block[m][2], av[m], bv0, m < 4 ? asf : asf_hi, bsf, m & 3, 2);
                            #pragma unroll
                            for (int m = 0; m < RowPanels; ++m)
                                Atom::fma(result.block[m][3], av[m], bv1, m < 4 ? asf : asf_hi, bsf, m & 3, 3);
                        } else {
                            #pragma unroll
                            for (int n = 0; n < Shape::NPanels; ++n) {
                                const uint4 bv = packet[weight_step * Shape::BWords + n * 32 + lane];
                                #pragma unroll
                                for (int m = 0; m < RowPanels; ++m)
                                    Atom::fma(result.block[m][n], av[m], bv, m < 4 ? asf : asf_hi, bsf, m & 3, n);
                            }
                        }
                    }
                    }
                }
            };
            if constexpr (Compact) {
                constexpr int Step = Shape::Stages;
                constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
                #pragma unroll 1
                for (int base = 0; base < Steady; base += Step) {
                    #pragma unroll
                    for (int sl = 0; sl < Step; ++sl) {
                        isa::wait_group<Ahead - 1>();
                        isa::sync_tsm();
                        issue_at(base + sl + Ahead, uint32_t((sl + Ahead) % Shape::Stages) * StageBytes, std::false_type{}, std::false_type{});
                        compute_at(uint32_t(sl) * StageBytes);
                    }
                }
                #pragma unroll 1
                for (int k = Steady; k < Shape::KGroups; ++k) {
                    if (k + Ahead <= Shape::KGroups)
                        isa::wait_group<Ahead - 1>();
                    else
                        isa::wait_all();
                    isa::sync_tsm();
                    if (k + Ahead < Shape::KGroups)
                        issue_at(k + Ahead, uint32_t((k + Ahead) % Shape::Stages) * StageBytes, std::false_type{}, std::false_type{});
                    compute_at(uint32_t(k % Shape::Stages) * StageBytes);
                }
            } else {
                constexpr uint32_t LastStage = uint32_t(Shape::Stages - 1) * StageBytes;
                uint32_t c_stage = 0u;
                uint32_t i_stage = uint32_t(Ahead % Shape::Stages) * StageBytes;
                #pragma unroll 1
                for (int k = 0; k < Shape::KGroups - Ahead; ++k) {
                    isa::wait_group<Ahead - 1>();
                    isa::sync_tsm();
                    issue_at(k + Ahead, i_stage, std::false_type{}, std::false_type{});
                    i_stage = (i_stage == LastStage) ? 0u : i_stage + StageBytes;
                    compute_at(c_stage);
                    c_stage = (c_stage == LastStage) ? 0u : c_stage + StageBytes;
                }
                #pragma unroll 1
                for (int k = Shape::KGroups - Ahead; k < Shape::KGroups; ++k) {
                    if (k + Ahead <= Shape::KGroups)
                        isa::wait_group<Ahead - 1>();
                    else
                        isa::wait_all();
                    isa::sync_tsm();
                    compute_at(c_stage);
                    c_stage = (c_stage == LastStage) ? 0u : c_stage + StageBytes;
                }
            }
            return result;
        } else {
        #pragma unroll
        for (int k = 0; k < Ahead; ++k)
            issue(k, slot_for(k), std::true_type{});
        auto compute = [&](int k) {
            // The load warps still join every pipeline wait and CTA barrier.
            if constexpr (DedicatedLoads) {
                if (warp >= ComputeWarps)
                    return;
            }
            // The first step owns A until the whole group has consumed it.
            const int step = k % ActivationSteps;
            const auto& inputs = slot_for(k);
            const auto* pair_base = weights_for(k) + (warp_n / 2) * 2 * Slices * weight_words;
            // Both K64 slices of a compact K128 packet use the same scale
            // word. Load it once before fetching the activation fragments.
            const int scale_lane = lane ^ first_n;
            uint32_t compact_scales = 0;
            if constexpr (Compact && Slices == 2)
                compact_scales = reinterpret_cast<const uint32_t*>(pair_base + 4 * Shape::BWords)[scale_lane];
            #pragma unroll
            for (int slice = 0; slice < Slices; ++slice) {
                auto load_a = [&](int row_group, uint4 (&av)[RowPanels]) {
                    // One transposed b16 load gives each group of four lanes the
                    // scale pairs for four M16 panels. Duplicate panel zero for
                    // unused selectors so even a short final tile stays in bounds.
                    static_assert(RowPanels <= 4);
                    const int panel = (lane >> 1) & 3;
                    const int scale_row = (row_group * RowPanels + (panel < RowPanels ? panel : 0)) * 16 + (lane & 1) * 8;
                    const uint32_t asf = isa::load_transposed_b16(inputs.sa + (step * Slices + slice) * M + scale_row);
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m) {
                        const int row = (row_group * RowPanels + m) * 16;
                        av[m] = Activation::load(inputs.a, row, step * Slices + slice);
                    }
                    return asf;
                };
                uint4 av[RowPanels];
                uint32_t asf = 0;
                if constexpr (!SplitN)
                    asf = load_a(warp_m, av);
                const auto* packet = pair_base + (slice / 2) * 4 * weight_words;
                const int weight_step = (warp_n % 2) * 2 + slice % 2;
                uint32_t bsf = 0;
                // Each lane supplies one N16 panel. The MMA B selector
                // broadcasts it within the group, including for full scales.
                const auto* sf = reinterpret_cast<const uint32_t*>(packet + 4 * Shape::BWords);
                if constexpr (Compact) {
                    const uint32_t packed = Slices == 2 ? compact_scales : sf[scale_lane];
                    bsf = ((packed >> (2 * weight_step)) & 0x03030303u) + origin;
                } else {
                    bsf = sf[weight_step * 32 + scale_lane];
                }
                if constexpr (SplitN) {
                    uint4 bv[2];
                    #pragma unroll
                    for (int n = 0; n < 2; ++n)
                        bv[n] = packet[weight_step * Shape::BWords + (first_n + n) * 32 + lane];
                    #pragma unroll
                    for (int group = 0; group < 2; ++group) {
                        asf = load_a(group, av);
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            #pragma unroll
                            for (int m = 0; m < RowPanels; ++m)
                                Atom::fma(result.block[m][group * 2 + n], av[m], bv[n], asf, bsf, m, n);
                        }
                    }
                } else if constexpr (M == 128 && RowPanels == 4 && Shape::NPanels == 4) {
                    const auto* bp = packet + weight_step * Shape::BWords + lane;
                    uint4 bv0 = bp[0];
                    uint4 bv1 = bp[32];
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m)
                        Atom::fma(result.block[m][0], av[m], bv0, asf, bsf, m, 0);
                    isa::schedule_boundary();
                    bv0 = bp[64];
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m)
                        Atom::fma(result.block[m][1], av[m], bv1, asf, bsf, m, 1);
                    isa::schedule_boundary();
                    bv1 = bp[96];
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m)
                        Atom::fma(result.block[m][2], av[m], bv0, asf, bsf, m, 2);
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m)
                        Atom::fma(result.block[m][3], av[m], bv1, asf, bsf, m, 3);
                } else {
                    #pragma unroll
                    for (int n = 0; n < Shape::NPanels; ++n) {
                        const uint4 bv = packet[weight_step * Shape::BWords + n * 32 + lane];
                        #pragma unroll
                        for (int m = 0; m < RowPanels; ++m)
                            Atom::fma(result.block[m][n], av[m], bv, asf, bsf, m, n);
                    }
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
                issue(k + Ahead, slot_for(k + Ahead), std::false_type{});
                compute(k);
                if constexpr (M < 96)
                    isa::schedule_boundary();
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
                issue(k + Ahead, slot_for(k + Ahead), std::false_type{});
            compute(k);
            if constexpr (M < 96)
                isa::schedule_boundary();
        }
        return result;
        }
    }
};

}  // namespace mma

// Routed and shared compute
template <int Rows>
struct TileGeometry {
    static constexpr bool TallWide160 = Rows == 192 && CanOrderExperts;
    static constexpr int TileMVal = TallWide160 ? 160 : Rows;
    // Two N128 gate tasks produce one K128 activation fragment.
    // An N512 gate task produces two fragments at once.
    static constexpr int N = tile_n<Rows>;
    // Routed-only medium/large-expert M96 uses 3 stages to reach occ=3 (108 CTAs).
    // Large-expert (>32 local experts) M32 uses 2 stages for occ=12 HBM saturation.
    // SE/few-expert M96 and TallWide160 keep 4 stages within occ=2.
    static constexpr bool LargeExpertM32 = CompactDecode && CompactExperts > 32 && Rows == 32;
    static constexpr int Stages = LargeExpertM32 ? 2 :
                                  N == 512 ? 3 :
                                  (Rows == 96 && SplitM96) ? 3 :
                                  (Rows == 96 || TallWide160) ? 4 :
                                  (!DeepPipeline || Rows >= 128) ? 3 : Rows == 16 ? 5 : 4;
    // Keep eight warps for M32 with either N256 or N512; M32 N128 uses two warps (64t).
    // M48 N512 uses eight warps (256t), M48/M64 N256 use four warps (128t).
    // M160 uses two M warps with five M16 panels each on N256.
    static constexpr int Panels = (Rows == 48 || Rows == 64) ? Rows / 16 :
                                  (Rows == 32 && N == 128) ? 2 :
                                  N == 512 ? 2 : Rows <= 32 ? 1 :
                                  TallWide160 ? 5 : Rows == 192 ? 3 : Rows / 32;
    static constexpr int Chunk = 64;
    static constexpr bool SplitDown = false;
    static constexpr int DownN = N;
    static constexpr bool PairA = (Rows == 32 || Rows == 48) && Stages == 3 && N >= 256;
    static constexpr int GateSteps = PairA && (H / 2 / Chunk) % 2 == 0 ? 2 : 1;
    static constexpr int DownSteps = PairA && (I / 2 / Chunk) % 2 == 0 ? 2 : 1;
    using Gate = mma::FP4Project<TileMVal, N, H / 2, Chunk, Stages, Panels, TileMVal, false, GateSteps, false>;
    using Down = mma::FP4Project<TileMVal, DownN, I / 2, Chunk, Stages, Panels, TileMVal, false, DownSteps, false>;
    using CompactGate = mma::FP4Project<TileMVal, N, H / 2, Chunk, Stages, Panels, TileMVal, false, GateSteps, true>;
    using CompactDown = mma::FP4Project<TileMVal, DownN, I / 2, Chunk, Stages, Panels, TileMVal, false, DownSteps, true>;
    static constexpr int Threads = Gate::Threads;
    static constexpr int Bytes = std::max(Gate::ScratchBytes, Down::ScratchBytes);
    static constexpr int CompactBytes = std::max(CompactGate::ScratchBytes, CompactDown::ScratchBytes);
};

template <int Height, int Width, int Panels, int Stages, int Unroll, bool Cached = false, int OverrideWidth = 0>
struct SharedGeometry {
    static constexpr int M = Height;
    static constexpr int N = Width;
    static constexpr int Cycles = Unroll;
    static constexpr bool CachedWeights = Cached;
    // M64 N128 streams 512B weight rows; NarrowMidN128 M128 N128 streams 256B weight rows;
    // PairedShared (M256 N128), other four-panel N128 tiles, and M128 N256 stream 64B weight rows.
    static constexpr int PacketWidth = OverrideWidth ? OverrideWidth :
                                       (N == 128 && Panels == 4)
                                           ? (Height == 64 ? 512 : Height == 256 ? 64
                                              : (Height == 128 && NarrowMidN128) ? 256 : 64)
                                           : (N == 256 && Height == 128 && Panels == 4 ? 64 : 0);
    using SharedGate = mma::DenseProject<M, N, H, Stages, Panels, PacketWidth>;
    using SharedDown = mma::DenseProject<M, N, I, Stages, Panels, PacketWidth>;
    static constexpr int Threads = SharedGate::Threads;
    static constexpr int Bytes = std::max(SharedGate::ScratchBytes, SharedDown::ScratchBytes);
};

// M128 N256 uses four stages to hide shared weight latency.
template <int Rows>
using SharedPlan = std::conditional_t<Rows == 16, SharedGeometry<32, 128, 2, 4, 1>,
                   std::conditional_t<Rows == 32,
                       std::conditional_t<NarrowM32N128, SharedGeometry<64, 128, 4, 3, 1>,
                                                         SharedGeometry<128, 256, 4, 3, 2>>,
                   std::conditional_t<Rows <= 64,
                                      SharedGeometry<128, 128, 4, 3, 1>,
                                      SharedGeometry<128, 256, 4, 4, 2>>>>;

// Match local SE work independently of the routed row pitch. A short
// batch can use a wider N stripe, while a tall one can reuse the weights
// for all rows in one pass on the M96 and M128 routed schedules.
using SmallShared32 = SharedGeometry<32, 128, 2, 3, 1>;
using ShortShared = SharedGeometry<64, 256, 2, 3, 1>;
using WideShared32 = SharedGeometry<32, 128, 1, 4, 1>;
using WideShared64 = SharedGeometry<64, 128, 1, 4, 1>;
using WideShared128 = SharedGeometry<128, 128, 2, 4, 1>;
using TallShared = SharedGeometry<192, 128, 4, 3, 1>;
using PairedShared = SharedGeometry<256, 128, 4, 4, 2>;
using CachedPairedShared = SharedGeometry<256, 128, 4, 4, 2, true, 256>;

template <int Height, bool First, int ProjectRows = slot_rows<Height>, bool CompactOnly = false>
__device__ __forceinline__ void project_tile(const Launch& p, int idx, int col, uint8_t* memory, int rows,
                                             int row_offset = 0) {
    constexpr int Rows = slot_rows<Height>;
    using G = TileGeometry<Height>;
    constexpr int K = First ? H / 2 : I / 2;
    constexpr bool use_gate_shape = First && !(G::SplitDown && ProjectRows <= 64);
    constexpr int N = use_gate_shape ? G::N : G::DownN;
    // M144 uses three M48 groups across two N64 stripes. The two
    // remaining warps issue loads. Use three stages for M144 with SE,
    // retaining the paired M128 loads. The routed-only pipeline uses
    // four single-step stages for both shapes.
    constexpr bool SingleStep = G::SplitDown && TallRoutedGate && Height == 192 && use_gate_shape &&
                                (ProjectRows == 144 || (ProjectRows == 128 && DeepPipeline));
    constexpr int Panels = ProjectRows == 144 ? 3 :
                           ProjectRows / (16 * (use_gate_shape ? G::Gate::MWarps : G::Down::MWarps));
    // A taller projection on M16 still uses its original scratch budget.
    constexpr int Stages = SingleStep && DeepPipeline ? 4 : ProjectRows > Height && !G::TallWide160 ? 2 : G::Stages;
    // For a full M128 projection, split each N64 stripe between its two
    // warps so they do not fetch the same B fragments from shared memory.
    // M128 with short expert lists also allows partial projections.
    // A split stripe requires the staged scatter, which may not fit for short K.
    constexpr bool SplitN = !First && N == 256 && G::Down::MWarps == 2 && !G::TallWide160 &&
                            (ProjectRows == 128 || (Height == 128 && FewExperts)) &&
                            G::Down::ScratchBytes >= ProjectRows * N * sizeof(bf16);
    // WaitAll moves W1 readiness checks ahead of the W2 K loop. Snapshot
    // falls back to per-stage checks if any column is still pending.
    constexpr bool WaitAll = !First && Height >= 32 &&
                             !(Height == 48 && CompactExperts < 24) &&
                             !(FewExperts && Height < 96);
    constexpr bool Snapshot = !First && !WaitAll;
    constexpr int ASteps = use_gate_shape && !SingleStep ? G::GateSteps : (WaitAll ? G::DownSteps : 1);
    using P = mma::FP4Project<ProjectRows, N, K, G::Chunk, Stages, Panels, Rows, SplitN, ASteps, CompactOnly>;
    static_assert(P::Threads == G::Threads && P::ScratchBytes <= (CompactOnly ? G::CompactBytes : G::Bytes));
    // Two activation buffers span four K steps. Unroll four turns of the
    // three weight slots so both buffer indices repeat at the loop boundary.
    // For M144 with SE, unroll two full turns of the three-stage loop.
    constexpr bool double_cycle = (ProjectRows == 144 && !DeepPipeline) ||
                                  (Rows == 128 && !FewExperts && Panels > 1);
    constexpr int Cycles = ASteps > 1 ? 4 : double_cycle ? 2 : 1;
    constexpr int Columns = (First ? 2 * I : H) / N;
    const int warp = threadIdx.x / 32;
    const int ring = p.options.ring_rows / Rows;
    const int expert = isa::first_lane(isa::load_bypass(&p.tiles[idx].expert));
    const int slot = idx % ring;
    const int gen = idx / ring;
    const Tile tile{expert, rows};
    const int base = slot * Rows;
    const int return_base = idx * Rows + row_offset;
    const int64_t packet = (int64_t(tile.expert) * Columns + col) * P::NWarps;
    const auto* a = (First ? p.grouped_x : p.mid) + int64_t(base + row_offset) * K;
    // MX scale pairs are column-major within the original receive slot.
    const auto* scales = reinterpret_cast<const uint16_t*>(First ? p.grouped_sf : p.mid_sf)
                         + int64_t(base) * (K / 32) + row_offset;
    const auto* weights = First ? p.w1 : p.w2;
    const auto* origins = First ? p.options.w1_origins : p.options.w2_origins;
    const uint32_t* ready = First ? (p.tile_ready + slot) : (p.finished_first + slot * MaskWords);
    const uint32_t ready_target = First ? uint32_t((gen + 1) * Rows) : uint32_t(gen);
    // Invalidate stale CE-L2 lines from prior generations only on ring wrap.
    if (gen) {
        if (!threadIdx.x) {
            if constexpr (First) {
                wait_for(ready, uint32_t((gen + 1) * Rows));
            } else {
                const uint32_t expected = uint32_t(gen) * (H / G::N);
                while (isa::load_bypass(p.options.retired + 2 * slot + 1) < expected)
                    isa::pause();
                (void)isa::acquire_device(p.options.retired + 2 * slot + 1);
            }
        }
        __syncthreads();
    }
    constexpr bool PreloadW2 = WaitAll && G::TallWide160 && !P::DedicatedLoads && ASteps == 1 && !P::SplitColumns;
    if constexpr (PreloadW2) {
        if (CompactOnly || origins) {
            constexpr bool tall = Rows == 192 && TallRoutedGate && !DeepPipeline;
            constexpr bool rotate = tall && !First && (ProjectRows == 64 || ProjectRows == 96);
            const int swarp = int(isa::first_lane(warp));
            const int issuer = rotate ? (swarp + 2) % P::ComputeWarps : swarp;
            if (issuer > 0 && issuer <= P::NWarps / 2) {
                constexpr int Words = mma::MXWeightWords<true>;
                constexpr int WWords = 2 * P::Slices * Words;
                constexpr int Width = P::template WeightCopyWidth<true>;
                const auto* b = mma::uniform_address(weights + packet * (K / 32) * Words);
                auto* stg = reinterpret_cast<typename P::Stage*>(memory);
                #pragma unroll
                for (int k = 0; k < P::Stages - 1; ++k) {
                    copy::WeightCopy<WWords, P::KGroups, Width, true>::issue(
                        stg[k].packets, b, issuer - 1, k);
                    isa::commit_group();
                }
            }
        }
    }
    __shared__ uint32_t complete;
    constexpr bool Warp0WaitAll = WaitAll && !P::DedicatedLoads &&
                                  !(Rows == 192 && TallRoutedGate && !DeepPipeline &&
                                    (ProjectRows == 64 || ProjectRows == 96));
    if constexpr (Warp0WaitAll) {
        // Only warp 0 issues ActivationCopy for p.mid/p.mid_sf; other warps
        // only read immutable weights and sync at FP4Project's first sync_tsm().
        if (warp == 0) {
            if (!threadIdx.x) {
                const uint32_t flip = -(uint32_t(gen) & 1u);
                constexpr int cols = 2 * I / G::N;
                uint32_t all;
                do {
                    all = 1u;
                    #pragma unroll
                    for (int word = 0; word < (cols + 31) / 32; ++word) {
                        const uint32_t bits = (word + 1) * 32 <= cols ? 0xffffffffu : (1u << (cols % 32)) - 1u;
                        const uint32_t value = isa::load_bypass(ready + word);
                        all &= value == (bits & ~flip);
                    }
                    if (!all)
                        isa::pause();
                } while (!all);
                asm volatile("" ::: "memory");
            }
            __syncwarp();
        }
    } else if constexpr (WaitAll || Snapshot) {
        if (!threadIdx.x) {
            const uint32_t flip = -(uint32_t(gen) & 1u);
            constexpr int cols = 2 * I / G::N;
            // WaitAll polls every word together. Each bit changes once before
            // W2 retires the slot. The wrap path above handles cache invalidation.
            // Snapshot samples once and acquires only a complete mask.
            uint32_t all;
            do {
                all = 1u;
                #pragma unroll
                for (int word = 0; word < (cols + 31) / 32; ++word) {
                    const uint32_t bits = (word + 1) * 32 <= cols ? 0xffffffffu : (1u << (cols % 32)) - 1u;
                    const uint32_t value = isa::load_bypass(ready + word);
                    if constexpr (WaitAll)
                        all &= value == (bits & ~flip);
                    else
                        all &= ((value ^ flip) & bits) == bits;
                }
                if (WaitAll && !all)
                    isa::pause();
            } while (WaitAll && !all);
            if constexpr (WaitAll) {
                asm volatile("" ::: "memory");
            } else {
                if (all)
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                complete = all;
            }
        }
        __syncthreads();
    }
    auto project = [&](auto compact) {
        constexpr bool Narrow = decltype(compact)::value;
        constexpr int Words = mma::MXWeightWords<Narrow>;
        const auto* b = weights + packet * (K / 32) * Words;
        // The dedicated load warps share the same N128 origin as the compute warps.
        const uint32_t origin = Narrow ? isa::load_bypass(
            origins + packet / 2 + (P::DedicatedLoads ? 0 : warp / P::MWarps / 2)) : 0u;
        if constexpr (WaitAll || Snapshot) {
            if (WaitAll || complete)
                return P::template run<false, (ASteps > 1 ? 4 : 1), First, Narrow, N, PreloadW2 && Narrow>(
                    a, scales, b, tile.rows, reinterpret_cast<typename P::Storage*>(memory),
                    nullptr, 0, origin);
        }
        return P::template run<!First, Cycles, First, Narrow, G::N>(
            a, scales, b, tile.rows, reinterpret_cast<typename P::Storage*>(memory),
            ready, ready_target, origin);
    };
    auto result = [&]() {
        if constexpr (CompactOnly)
            return project(std::true_type{});
        else
            return origins ? project(std::true_type{}) : project(std::false_type{});
    }();
    const int column = col * P::NWarps + warp / P::MWarps;
    const int panel = warp % P::MWarps * 16 * Panels;
    if constexpr (First) {
        if (gen) {
            if (!threadIdx.x)
                wait_for(p.options.retired + 2 * slot + 1, gen * (H / G::N));
            __syncthreads();
        }
        // Keep the slot reuse barrier above uniform across all warps.
        if constexpr (P::DedicatedLoads) {
            if (warp >= P::ComputeWarps)
                return;
        }
        constexpr bool FullPanel = G::SplitDown || G::TallWide160 || (Rows == 128 && FewExperts) ||
                                   (Rows == 96 && MediumExperts);
        constexpr bool PairPeak = (Height == 96 && DenseM96) ||
                                  (Height == 192 && TallRoutedGate && !DeepPipeline && ProjectRows > 128);
        constexpr int StageBytes = ProjectRows * ((P::NWarps * 4 + 4) * 4 + P::NWarps);
        if constexpr (!G::SplitDown && N >= 256 && ProjectRows >= 32 && P::ScratchBytes >= StageBytes) {
            activate_staged<Rows, ProjectRows, N, P, true>(p, result.block, tile.rows, base, col, memory);
        } else {
            activate<Rows, Panels, FullPanel, PairPeak>(p, result.block, tile.rows, base, panel, column);
        }
    } else if constexpr ((N >= 256 || (NarrowM32N128 && Height == 32)) &&
                         P::ScratchBytes >= ProjectRows * N * sizeof(bf16)) {
        // For these projections, stage whole panels to avoid divergent shared
        // stores. Only live rows have return descriptors and reach the scatter.
        constexpr bool StagePadding = G::TallWide160 || Height >= 96 ||
                                      (Height == 192 && TallRoutedGate && (DeepPipeline || ProjectRows <= 96)) ||
                                      (Height == 96 && MediumExperts);
        routed_staged_store<ProjectRows, N, P, StagePadding>(
            p, result, tile.rows, return_base, col, memory);
    } else {
        // For N128 each warp can return its own fragments directly.
        routed_store<Panels>(p, result.block, tile.rows, return_base, column, threadIdx.x % 32, panel);
    }
}

template <typename G>
constexpr int shared_columns = std::max(std::max(2 * I, H) / G::N,
                                        (G::M + G::Threads / 32 - 1) / (G::Threads / 32));

template <int Height, bool Assist, bool OrderExperts, bool SkipPack = false, bool CompactOnly = false>
__device__ __forceinline__ void compute_queue(const Launch& p, int workers);

template <typename G, int RefillRows = 0, bool RefillOrder = false, bool CompactOnly = false>
__global__ void shared_kernel(Launch p, int teams, int workers = 0) {
    constexpr int Gates = 2 * I / G::N, Down = H / G::N;
    constexpr int Warps = G::Threads / 32;
    constexpr bool Coalesce = true;
    constexpr bool StageStore = true;
    extern __shared__ __align__(128) uint8_t memory[];
    trace_unit(p, 3);
    auto& q = queues(p);
    // Invalidate stale CE-L2 lines once at kernel entry so SharedDown and
    // inline routed refill can wait on bypass flags without mid-flight flushes.
    if (!threadIdx.x)
        (void)isa::acquire_device(q.se_quant_done);
    // Each team owns a disjoint, strided set of M tiles and a private
    // gate/quantization barrier. A partial last tile belongs to just one team.
    const int team = int(blockIdx.x) % teams;
    const int column = int(blockIdx.x) / teams;
    const int width = int(gridDim.x) / teams;
    const int tiles = (p.tokens + G::M - 1) / G::M;
    const int count = (tiles - team + teams - 1) / teams;
    constexpr bool NMajor = G::CachedWeights;
    constexpr bool RtW = !G::CachedWeights;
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
    // Start with CTAs that skipped the last partial gate wave.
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
    // Let weight loads run while the activation loader waits for its team.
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
    if constexpr (RefillRows > 0) {
        compute_queue<RefillRows, false, RefillOrder, true, CompactOnly>(p, workers);
    }
}

// Size each projection from the rows received, independently of the
// outgoing batch size used to choose the receive pitch.
template <int Height, bool First, bool CompactOnly = false>
__device__ __forceinline__ void project_live_rows(const Launch& p, int idx, int col, uint8_t* memory, bool paired) {
    constexpr int ShortRows = short_rows<Height>;
    constexpr int SmallRows = Height == 128 && !TileGeometry<Height>::TallWide160
        ? 16 * TileGeometry<Height>::Gate::MWarps : ShortRows;
    const int rows = isa::load_bypass(&p.tiles[idx].rows);
    if constexpr (First && TileGeometry<Height>::SplitDown) {
        if (paired)
            return project_tile<Height, true, 64, CompactOnly>(p, idx, col / 2, memory, rows);
        if (rows <= 128)
            return project_tile<Height, true, 128, CompactOnly>(p, idx, col, memory, rows);
        if constexpr (TallRoutedGate) {
            if (rows <= 144)
                return project_tile<Height, true, 144, CompactOnly>(p, idx, col, memory, rows);
        }
        return project_tile<Height, true, 192, CompactOnly>(p, idx, col, memory, rows);
    } else if constexpr (TileGeometry<Height>::SplitDown) {
        if (paired)
            col /= 2;
        // Each N256 column has two tickets. Short tiles only need the first range.
        constexpr int Columns = H / TileGeometry<Height>::DownN;
        const int leading = rows <= ShortRows ? rows : rows <= 160 ? 64 : 96;
        const int offset = col < Columns ? 0 : leading;
        const int live = col < Columns ? leading : rows - leading;
        if (!live) {
            // No projection barrier on this path. All warps must read the
            // current ticket before thread zero can claim the next one.
            __syncthreads();
            return;
        }
        col %= Columns;
        if (live <= 64)
            return project_tile<Height, false, 64, CompactOnly>(p, idx, col, memory, live, offset);
        if (live <= 96)
            return project_tile<Height, false, 96, CompactOnly>(p, idx, col, memory, live, offset);
        return project_tile<Height, false, 128, CompactOnly>(p, idx, col, memory, live, offset);
    } else if constexpr (TileGeometry<Height>::TallWide160) {
        if (rows <= 128)
            return project_tile<Height, First, 128, CompactOnly>(p, idx, col, memory, rows);
        return project_tile<Height, First, 160, CompactOnly>(p, idx, col, memory, rows);
    } else {
        if constexpr (Height == 128) {
            if (rows > SmallRows && rows <= 64)
                return project_tile<Height, First, 64, CompactOnly>(p, idx, col, memory, rows);
        }
        if (ShortRows == slot_rows<Height> || rows > ShortRows)
            project_tile<Height, First, slot_rows<Height>, CompactOnly>(p, idx, col, memory, rows);
        else if (SmallRows < ShortRows && rows <= SmallRows)
            project_tile<Height, First, SmallRows, CompactOnly>(p, idx, col, memory, rows);
        else
            project_tile<Height, First, ShortRows, CompactOnly>(p, idx, col, memory, rows);
    }
}

template <int Height, bool Assist, bool OrderExperts, bool SkipPack, bool CompactOnly>
__device__ __forceinline__ void compute_queue(const Launch& p, int workers_arg) {
    const bool entry_acq = workers_arg < 0;
    const int workers = workers_arg & 0x7fffffff;
    constexpr int Rows = slot_rows<Height>;
    constexpr int L1 = 2 * I / tile_n<Height>, L2 = H / tile_n<Height>;
    extern __shared__ __align__(128) uint8_t memory[];
    __shared__ uint32_t ticket;
    __shared__ Schedule plan;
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
    // Limit short queues to the available W1 parallelism. Extra consumers
    // would occupy the same CUs while waiting for those producers.
    if ((Assist && reuse) || blockIdx.x >= uint32_t(plan.tiles) * L1)
        return;
    const uint32_t total = plan.tiles * (L1 + L2);
    const uint32_t w1_count = plan.tiles * L1;
    // Keep both ticket counters in N128 units. When every local expert
    // fits in M64, claim a pair at a time and compute it as a single N256.
    const bool paired = TileGeometry<Height>::SplitDown && !reuse && isa::load_bypass(&q.peak) <= 64;
    const unsigned step = paired ? 2 : 1;
    bool take_down = false;
    bool drained = false;
    // For long single-row-warp projections, keep weight loads grouped by
    // projection until the last wave of W1 claims.
    const bool late = TileGeometry<Height>::Gate::MWarps == 1 && tile_n<Height> == 256 &&
                      w1_count > 5u * workers;
    // On short M16 queues, publish before competing for a W2 ticket.
    // Allow one tile beyond the main grid for concurrent helpers.
    const bool eager = Height == 16 && w1_count <= uint32_t(workers + L1);
    // Space out W2 claims to keep neighboring W1 columns together. A
    // wrapping queue still alternates every eligible claim to retire slots.
    using G = TileGeometry<Height>;
    using Gate = typename G::Gate;
    constexpr uint32_t down_mask = G::SplitDown || G::TallWide160 || (Height == 48 && CompactExperts >= 24) ? 3u :
                                   Gate::MPanels == 4 && Gate::MWarps > 1 ? (FewExperts ? 7u : 3u) : 1u;
    auto publish = [&](int job) {
        if (!threadIdx.x) {
            const int idx = job / L1, col = job % L1;
            const int slot = idx % ring;
            // A paired N256 gate owns two adjacent bits in the N128 mask.
            // Even starting columns keep a pair inside one word. Subtract
            // on odd ring generations to clear each bit without a reset.
            const uint32_t bit = (paired ? 3u : 1u) << (col % 32);
            atomicAdd(p.finished_first + slot * MaskWords + col / 32,
                      (idx / ring) & 1 ? 0u - bit : bit);
            // Count retired tiles for dispatch slot reuse and optional overlap checks.
            if (reuse || p.options.placement) {
                const uint32_t prior = atomicAdd(p.options.retired + 2 * slot, step);
                if (p.options.placement && (prior + step) % L1 == 0)
                    atomicAdd(&q.ready, 1u);
            }
        }
    };
    int retired = -1;
    for (;;) {
        if (!threadIdx.x) {
            uint32_t n = atomicAdd(take_down ? &q.w2_ticket : &q.w1_ticket, step);
            if (!take_down && n >= w1_count) {
                n = atomicAdd(&q.w2_ticket, step);
                drained = take_down = true;
            }
            ticket = take_down ? w1_count + n : n;
            const bool eligible = !plan.columns_first && n + step >= uint32_t(plan.first) &&
                                  (reuse || (late || eager ? n + workers >= w1_count :
                                             L1 > L2 || (G::TallWide160 ? (plan.tiles <= 8 ? (!(n & 3u) && n + uint32_t(L1) < w1_count) : !(n & 1u)) : !(n & down_mask))));
            take_down = drained || (!take_down && eligible);
        }
        if (retired >= 0)
            isa::wait_stores();
        isa::sync_tsm();
        // The ticket barrier joins deferred W1 stores, even on exit.
        if (retired >= 0)
            publish(retired);
        retired = -1;
        if (ticket >= total)
            break;
        const bool first = ticket < w1_count;
        if (first) {
            const int job = int(ticket);
            const int idx = job / L1, col = job % L1;
            project_live_rows<Height, true, CompactOnly>(p, idx, col, memory, paired);
            if (eager) {
                isa::wait_stores();
                __syncthreads();
                publish(job);
            } else {
                retired = job;
            }
        } else {
            const int job = int(ticket - w1_count);
            const int idx = plan.columns_first ? job % plan.tiles : job / L2;
            const int col = plan.columns_first ? job / plan.tiles : job % L2;
            project_live_rows<Height, false, CompactOnly>(p, idx, col, memory, paired);
            // The ticket barrier protects shared memory on the next iteration.
            // Only a wrap needs an earlier barrier before retiring this slot.
            if (reuse) {
                __syncthreads();
                if (!threadIdx.x) {
                    const int slot = idx % ring;
                    if constexpr (G::SplitDown) {
                        // An empty second range skips the projection's W1 wait. Keep
                        // the prior W2 count stable until all W1 columns have seen it.
                        const int generation = idx / ring;
                        if (generation && col >= L2 / 2)
                            wait_for(p.options.retired + 2 * slot, (generation + 1) * L1);
                    }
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

template <int Height, bool Assist, bool OrderExperts, bool SkipPack = false, bool CompactOnly = false,
          std::enable_if_t<!TileGeometry<Height>::SplitDown, int> = 0>
__global__ void compute(Launch p, int workers) {
    compute_queue<Height, Assist, OrderExperts, SkipPack, CompactOnly>(p, workers);
}

template <int Height, bool Assist, bool OrderExperts, bool SkipPack = false, bool CompactOnly = false,
          std::enable_if_t<TileGeometry<Height>::SplitDown, int> = 0>
__global__ __launch_bounds__(TileGeometry<Height>::Threads, 1) void compute(Launch p, int workers) {
    compute_queue<Height, Assist, OrderExperts, SkipPack, CompactOnly>(p, workers);
}

__global__ void pack_input_kernel(Launch p) {
    trace_unit(p, 1);
    auto* local = p.peers[p.rank];
    const auto* input = reinterpret_cast<const uint4*>(p.input);
    auto* x = reinterpret_cast<uint32_t*>(local + p.x_offset);
    auto* sf_out = local + p.sf_offset;
    const uint32_t stripes = uint32_t(p.tokens) * (H / 256);
    auto* counts = p.route_counts;
    constexpr uint32_t Passes = 4;
    constexpr uint32_t Warps = 8;
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t batch = Warps * Passes;
    const uint32_t total_batches = (stripes + batch - 1u) / batch;
    const uint32_t chunk = ((total_batches + gridDim.x - 1u) / gridDim.x) * batch;
    __shared__ uint32_t claim;
    __shared__ __align__(16) uint8_t tsm_sf[Warps][Passes][8];
    if (!threadIdx.x)
        claim = atomicAdd(counts, chunk);
    isa::sync_tsm();
    const uint32_t first = claim;
    if (first >= stripes)
        return;
    const uint32_t end = min(stripes, first + chunk);
    for (uint32_t base = first; base < end; base += batch) {
        const uint32_t s0 = base + warp * Passes;
        if (s0 + Passes <= end) {
            uint4 vs[Passes];
            #pragma unroll
            for (uint32_t j = 0; j < Passes; ++j)
                vs[j] = isa::load_bypass(input + int64_t(s0 + j) * 32 + lane);
            uint32_t pk[Passes];
            #pragma unroll
            for (uint32_t j = 0; j < Passes; ++j) {
                isa::wait_loads(Passes - 1 - j);
                uint32_t exp_j = 0;
                pk[j] = quant_linear_u4(vs[j], exp_j);
                if ((lane & 3) == 0)
                    tsm_sf[warp][j][lane >> 2] = uint8_t(exp_j);
            }
            __syncwarp();
            isa::store_bulk(reinterpret_cast<uint4*>(x + int64_t(s0) * 32) + lane,
                            make_uint4(pk[0], pk[1], pk[2], pk[3]));
            if (lane < 8)
                isa::store_bypass(reinterpret_cast<uint32_t*>(sf_out + int64_t(s0) * 8) + lane,
                                  reinterpret_cast<const uint32_t*>(tsm_sf[warp])[lane]);
        } else {
            for (uint32_t j = 0; j < Passes; ++j) {
                if (s0 + j < end)
                    pack_input(input, x, sf_out, s0 + j);
            }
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

// All local kernels have retired at this join. Publish even from ranks with
// no tokens. Each output group acquires only the peers named by its slots.
template <int Threads, bool FullToken = false, bool PrefetchShared = false>
__global__ void finalize(Launch p) {
    trace_unit(p, 2);
    auto& q = queues(p);
    const uint32_t epoch = isa::load_bypass(&q.metadata);
    // Dispatch has retired. Consume its start epoch once so a resident
    // warp publishes to every peer before waiting for remote output.
    const int lane = int(threadIdx.x) - (Threads - 32);
    if (lane >= 0) {
        const bool owner = lane == 0 && atomicExch(&q.start, 0u) == epoch;
        if (__ballot_sync(0xffffffffu, owner)) {
            // All producers and late claims have retired at the stream join.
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

// The mask names CE groups and a CU subset within each CE. Probe for a
// partially fused CE so it is placed in dispatch and compute gets full CEs.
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
    // Keep the same masks across tile sizes and asymmetric batches.
    for (int i = 0; i < SP_MOE_DISPATCH_CES; ++i) {
        const unsigned bit = (i == 0 && hole_ce) ? hole_ce :
            ((CompactDecode && CompactExperts * 48 < 256 * TopK)
                 ? (1u << (31 - __builtin_clz(compute_ce)))
                 : (compute_ce & -compute_ce));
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

constexpr int CompactDispatchBlocks = 8;

template <int Rows>
constexpr int GridIndex = Rows == 16 ? 0 : Rows == 32 ? 1 : Rows == 48 ? 2 :
                          Rows == 64 ? 3 : Rows == 96 ? 4 : Rows == 128 ? 5 : 6;

// Dense M96 uses M256 directly above 128 tokens on one dispatch CE.
constexpr bool CanPairShared = CanOrderExperts && SP_MOE_DISPATCH_CES == 1;
template <int Rows>
constexpr bool UsePairedShared = CanPairShared && Rows >= 96;
template <int Rows>
constexpr bool UseTallShared = CanOrderExperts && ((Rows == 96 && !(CanPairShared && DenseM96)) ||
                                                   Rows == 128 || (Rows == 192 && TallRoutedGate));

template <int Rows, typename Plan>
constexpr bool InlineRefill = (Rows >= 32 && Rows <= 192) &&
                              Plan::Threads == TileGeometry<Rows>::Threads;

template <int Rows>
constexpr bool UseSplitCompact = Rows >= 96 || (CompactDecode && CompactExperts > 32 && Rows == 32);

template <int Rows>
inline hggcError_t configure(const Partition& part, FP4BlockBudget& budget) {
    using G = TileGeometry<Rows>;
    using S = SharedPlan<Rows>;
    constexpr bool SplitCompact = UseSplitCompact<Rows>;
    constexpr int HotBytes = SplitCompact ? G::CompactBytes : G::Bytes;
    int cold_routed = 0, cold_helper = 0;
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
        // Only kernel variants using this role share its occupancy limit.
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
            if constexpr (OrderExperts && Rows == 96) {
                auto light = reinterpret_cast<const void*>(dispatch<Rows, 512, ExpertOrder::ShortFirst>);
                if (auto err = bind(light, part.dispatch_mask); err != hggcSuccess)
                    return err;
            }
        }
        if constexpr (CompactDecode) {
            auto helper = reinterpret_cast<const void*>(compute<Rows, true, OrderExperts, false, SplitCompact>);
            if (auto err = configure_role(helper, part.dispatch_mask, part.dispatch_units,
                                          G::Threads, HotBytes, budget.helper); err != hggcSuccess)
                return err;
            if constexpr (SplitCompact) {
                auto cold_helper_fn = reinterpret_cast<const void*>(compute<Rows, true, OrderExperts, false, false>);
                if (auto err = configure_role(cold_helper_fn, part.dispatch_mask, part.dispatch_units,
                                              G::Threads, G::Bytes, cold_helper); err != hggcSuccess)
                    return err;
            }
        }
        auto main = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts, false, SplitCompact>);
        if (auto err = configure_role(main, part.compute_mask, part.compute_units, G::Threads, HotBytes, budget.routed);
            err != hggcSuccess)
            return err;
        if constexpr (SplitCompact) {
            auto cold_main_fn = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts, false, false>);
            if (auto err = configure_role(cold_main_fn, part.compute_mask, part.compute_units, G::Threads, G::Bytes, cold_routed);
                err != hggcSuccess)
                return err;
        }
        if constexpr (CompactDecode && Rows >= 96) {
            auto refill_k = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts, true, SplitCompact>);
            if (auto err = configure_role(refill_k, part.compute_mask, part.compute_units, G::Threads, HotBytes, budget.routed);
                err != hggcSuccess)
                return err;
        }
        return hggcSuccess;
    };
    // Ordered M192 launches always use long-first.
    if constexpr (Rows != 192 || !CanOrderExperts) {
        if (auto err = configure_queue(std::false_type{}); err != hggcSuccess)
            return err;
    }
    if constexpr (CanOrderExperts && (Rows >= 96 || (Rows == 48 && NarrowMidN128))) {
        if (auto err = configure_queue(std::true_type{}); err != hggcSuccess)
            return err;
    }
    auto configure_shared = [&](auto shape) {
        using Plan = decltype(shape);
        constexpr bool Inline = InlineRefill<Rows, Plan>;
        constexpr int Bytes = Inline ? std::max(Plan::Bytes, HotBytes) : Plan::Bytes;
        int& target = budget.shared;
        if constexpr (Inline && SplitCompact) {
            // Cold non-compact fallback runs FP8 SE without inline routed refill.
            if (auto err = configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, 0, false, false>),
                                          part.compute_mask, part.compute_units, Plan::Threads, Plan::Bytes, target);
                err != hggcSuccess)
                return err;
        }
        if constexpr (Inline && CanOrderExperts && (Rows >= 96 || (Rows == 48 && NarrowMidN128))) {
            if (auto err = configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, Rows, true, SplitCompact>),
                                          part.compute_mask, part.compute_units, Plan::Threads, Bytes, target);
                err != hggcSuccess)
                return err;
            if constexpr (std::is_same_v<Plan, WideShared64> || std::is_same_v<Plan, WideShared128> ||
                          std::is_same_v<Plan, PairedShared> || std::is_same_v<Plan, CachedPairedShared> ||
                          Rows == 192) {
                return hggcSuccess;
            } else {
                return configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, Rows, false, SplitCompact>),
                                      part.compute_mask, part.compute_units, Plan::Threads, Bytes, target);
            }
        } else {
            return configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, Inline ? Rows : 0, false, Inline && SplitCompact>),
                                  part.compute_mask, part.compute_units, Plan::Threads, Bytes, target);
        }
    };
    if (auto err = configure_shared(S{}); err != hggcSuccess)
        return err;
    if constexpr (Rows == 32) {
        if constexpr (NarrowM32N128)
            return configure_shared(SmallShared32{});
        else
            return configure_shared(ShortShared{});
    }
    if constexpr (Rows == 48)
        return configure_shared(SharedPlan<16>{});
    if constexpr (FewExperts && Rows == 64) {
        if (auto err = configure_shared(WideShared32{}); err != hggcSuccess)
            return err;
        return configure_shared(SharedPlan<16>{});
    }
    if constexpr (Rows == 96 && CanOrderExperts) {
        if (auto err = configure_shared(WideShared64{}); err != hggcSuccess)
            return err;
        if (auto err = configure_shared(WideShared128{}); err != hggcSuccess)
            return err;
    }
    if constexpr (UsePairedShared<Rows>) {
        if (auto err = configure_shared(PairedShared{}); err != hggcSuccess)
            return err;
        if (auto err = configure_shared(CachedPairedShared{}); err != hggcSuccess)
            return err;
    }
    if constexpr (UseTallShared<Rows>) {
        if (auto err = configure_shared(TallShared{}); err != hggcSuccess)
            return err;
    }
    return hggcSuccess;
}

// Calibration happens once per workspace before capture. CE splits have
// distinct JIT modules so changing one cannot retarget another graph.
inline hggcError_t configure_all(FP4GridConfig& grids, int show) {
    Partition part{};
    if (auto err = partition(part); err != hggcSuccess)
        return err;
    grids.dispatch_units = part.dispatch_units;
    grids.compute_units = part.compute_units;
    if constexpr (CompactDecode) {
        if (auto err = bind(reinterpret_cast<const void*>(pack_input_kernel), part.compute_mask); err != hggcSuccess)
            return err;
    }
    if (auto err = configure<16>(part, grids.tiles[0]); err != hggcSuccess)
        return err;
    if (auto err = configure<32>(part, grids.tiles[1]); err != hggcSuccess)
        return err;
    if (auto err = configure<48>(part, grids.tiles[2]); err != hggcSuccess)
        return err;
    if (auto err = configure<64>(part, grids.tiles[3]); err != hggcSuccess)
        return err;
    if (auto err = configure<96>(part, grids.tiles[4]); err != hggcSuccess)
        return err;
    if (auto err = configure<128>(part, grids.tiles[5]); err != hggcSuccess)
        return err;
    if (auto err = configure<192>(part, grids.tiles[6]); err != hggcSuccess)
        return err;
    if (show) {
        std::printf("[SP MoE] dispatch=%08x compute+shared+finalize=%08x dispatch_units_min=%d compute_units_min=%d\n",
                    part.dispatch_mask, part.compute_mask, grids.dispatch_units, grids.compute_units);
        std::fflush(stdout);
    }
    // Finalize runs after all streams join, so leave it unbound to use every CU.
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
    constexpr bool SplitCompact = UseSplitCompact<Rows>;
    const bool compact_w = SplitCompact && p.options.w1_origins != nullptr && p.options.w2_origins != nullptr;
    // Only concurrent users of the compute partition need the common
    // residency bound. A rank with no local SE can use its full routed grid.
    int grid = has_se ? std::min(budget.routed, budget.shared) : budget.routed;
    if constexpr (SplitCompact) {
        if (!compact_w) {
            const int cold_occ = G::Bytes > 128 * 1024 ? 1 : 2;
            grid = std::min(grid, cold_occ * p.options.grids.compute_units);
        }
    }
    // At one to two rows per expert, a short queue leaves little work
    // for a second wave. Reduce contention at the end of the queue.
    if constexpr (Rows == 16 && CompactDecode) {
        if (compact && CompactExperts * (H / G::N) <= 2 * grid &&
            p.tokens * TopK >= CompactExperts && p.tokens * TopK <= 2 * CompactExperts)
            grid = grid * 7 / 8;
    }
    const bool parallel_dispatch = compact && PullGroups<Rows> != 0;
    // For sparse M16 tiles, use a full CE of pulls once the return
    // grid has enough five-warp groups to keep the reduction busy.
    const bool narrow_dispatch = compact && Rows == 16 && H % 1280 == 0 &&
                                 (has_se || p.tokens * TopK <= 2 * CompactExperts) &&
                                 p.tokens * (H / 1280) >= 32;
    const int tiles = (p.tokens + S::M - 1) / S::M;
    // Use a single full-width team on CachedPairedShared / CachedWideShared256 so each CTA keeps
    // its weight stripe hot in CE-L2 across all M tiles in the N-major loop.
    const bool single = compact && (S::CachedWeights ||
                        (SP_MOE_DISPATCH_CES == 1 && Rows == 128 && S::M == 128 && tiles == 3));
    const int teams = has_se ? std::min(tiles, std::min(Rows > 64 && !single ? 2 : 1, grid - 1)) : 0;
    if (has_se && (!teams || !p.options.shared_stream || p.options.shared_stream == side ||
                   p.options.shared_stream == stream || !p.options.shared_done))
        return hggcErrorInvalidConfiguration;
    // Explicit graph nodes drop the dispatch masks on Sail 2.2. Capture
    // independent stream roots and join them only at finalize.
    if (auto err = hggcEventRecord(start, stream); err != hggcSuccess)
        return err;
    if (auto err = hggcStreamWaitEvent(side, start, 0); err != hggcSuccess)
        return err;
    constexpr int gates = 2 * I / S::N;
    int width = shared_columns<S>;
    constexpr bool tall_gate = Rows == 192 && TallRoutedGate;
    // A 320-thread CTA covers one token in two passes of eight BF16 values per thread.
    constexpr int PairThreads = 320;
    constexpr bool FusedTall = tall_gate && !DeepPipeline && H == 2 * PairThreads * 8;
    if constexpr ((Rows == 128 || tall_gate) && CanPairShared && S::M == TallShared::M) {
        // Before the grid cap, target two W1 passes on a tall routed gate
        // if W2 can finish in at most three passes at that width.
        constexpr int gate_width = (gates + 1) / 2;
        if constexpr (tall_gate && H / S::N <= 3 * gate_width) {
            width = gate_width;
        } else if (!FewExperts || p.tokens <= TallShared::M - TileM) {
            width = (std::max(gates, H / S::N) + 1) / 2;
        }
    } else if constexpr (SP_MOE_DISPATCH_CES == 1 && S::M == 128 && (Rows == 128 || tall_gate)) {
        // Leave room for routed work. One SE tile can share two passes
        // across a short expert list. Two teams target three gate passes.
        if (FewExperts && compact && teams == 1 && !G::TallWide160)
            width = (width + 1) / 2;
        else if (compact && teams == 2 && !G::TallWide160)
            width = std::min(width, (gates * tiles + 3 * teams - 1) / (3 * teams));
    } else if constexpr (Rows == 32 && !NarrowM32N128 && S::M == ShortShared::M) {
        // Estimate one routed tile per local expert. On a long queue,
        // spread the shared projection over three passes to free routed slots.
        if (compact && CompactExperts * (2 * I / G::N) > 3 * grid)
            width = (width + 2) / 3;
    } else if constexpr (Rows == 32 || Rows == 48) {
        // With inline refill on M48, full W2 width lets early CTAs immediately join routed work.
        width = tiles == 2 ? (Rows == 48 ? shared_columns<S> : (2 * gates + 2) / 3) : shared_columns<S>;
    }
    // With inline refill on PairedShared, size width to divide W1 gates per team
    // so no CTAs spin at the SE_QUANT gate barrier (any uneven W2 tail refills routed immediately).
    if constexpr (CompactDecode && S::M == PairedShared::M && InlineRefill<Rows, S>) {
        if (compact && teams > 0)
            width = (gates + teams - 1) / teams;
    } else if constexpr (CompactDecode && (Rows == 48 || Rows == 96 || Rows == 192) && InlineRefill<Rows, S>) {
        if (compact && teams == 1 && tiles == 1 && width > gates)
            width = gates;
    }
    const int dense = teams ? teams * std::min(width, (grid - 1) / teams) : 0;
    const int workers = grid - dense;
    if (parallel_dispatch) {
        // A short M48 batch needs only half a grid. On a single CE,
        // M32 and non-SE M48 otherwise use three pull CTAs per unit.
        const bool limited = Rows <= 48 || (has_se && Order == ExpertOrder::ShortFirst);
        // Use all four resident 512-thread pull slots per dispatch unit on
        // TallWide160 and ordered M96 for balanced pulls across the dispatch CE.
        const int pulls = (G::TallWide160 ||
                           ((FewExperts || CanOrderExperts) && Rows == 96 && Order != ExpertOrder::ShortFirst))
                              ? 4 * p.options.grids.dispatch_units :
                          Rows == 48 && p.tokens <= S::M / 2 ? CompactDispatchBlocks / 2 :
                          (SP_MOE_DISPATCH_CES == 1 && (Rows == 32 || Rows == 48))
                              ? 3 * p.options.grids.dispatch_units :
                          limited ? std::min(CompactDispatchBlocks, 2 * p.options.grids.dispatch_units) :
                          CompactDispatchBlocks;
        dispatch<Rows, 512, Order><<<pulls, 512, 0, stream>>>(p, pulls);
    } else {
        const int units = p.options.grids.dispatch_units;
        const int pulls = narrow_dispatch ? std::max(4, units) : units;
        // With at most one warp of experts, a short local batch can still
        // receive full tiles. Reserve four 8-warp pull CTAs per dispatch
        // unit. Only compact routing can retire CTAs without a grid barrier.
        const int blocks = compact && Rows == 16 && CompactExperts <= 32 ? 4 * units : pulls;
        dispatch<Rows><<<blocks, dispatch_threads<Rows>, 0, stream>>>(p, pulls);
    }
    if (auto err = hggcGetLastError(); err != hggcSuccess)
        return err;
    const bool sep_pack = CompactDecode && p.input && compact && Rows >= 96 && p.tokens >= 64 && compact_w;
    int helper_blocks = 0;
    if constexpr (CompactDecode) {
        // When one down-projection tile per expert fits in two waves,
        // a full refill grid mostly contends for the last few tickets.
        const bool short_queue = Rows == 16 && CompactExperts * (H / G::N) <= 2 * budget.routed;
        const int resident = short_queue ? std::min(budget.helper, 2 * CompactDispatchBlocks) : budget.helper;
        // Keep enough helpers to reuse the dispatch partition after the pulls on small tiles.
        const int refill = (Rows < 96 && parallel_dispatch) ? CompactDispatchBlocks : 0;
        helper_blocks = std::max(resident, narrow_dispatch ? 20 : refill);
        if constexpr (SplitCompact) {
            if (!compact_w) {
                const int cold_occ = G::Bytes > 128 * 1024 ? 1 : 2;
                helper_blocks = std::min(helper_blocks, cold_occ * p.options.grids.dispatch_units);
            }
        }
    }
    auto launch_helper = [&]() -> hggcError_t {
        if constexpr (CompactDecode) {
            if constexpr (SplitCompact) {
                if (compact_w)
                    compute<Rows, true, OrderExperts, false, true><<<helper_blocks, G::Threads, G::CompactBytes, stream>>>(p, workers);
                else
                    compute<Rows, true, OrderExperts, false, false><<<helper_blocks, G::Threads, G::Bytes, stream>>>(p, workers);
            } else {
                compute<Rows, true, OrderExperts, false, false><<<helper_blocks, G::Threads, G::Bytes, stream>>>(p, workers);
            }
            return hggcGetLastError();
        }
        return hggcSuccess;
    };
    // Submit helper on stream before SE/routed work on large SE batches so
    // dispatch-CE helpers start immediately once dispatch finishes.
    const bool early_helper = CompactDecode && Rows >= 96 && has_se;
    if (early_helper) {
        if (auto err = launch_helper(); err != hggcSuccess)
            return err;
    }
    // Launch shared_kernel before routed compute so SE immediately starts during
    // dispatch/pack_input instead of waiting behind routed CTAs on the compute CUs.
    if (has_se) {
        if (auto err = hggcStreamWaitEvent(p.options.shared_stream, start, 0); err != hggcSuccess)
            return err;
        if constexpr (InlineRefill<Rows, S>) {
            if constexpr (SplitCompact) {
                if (compact_w) {
                    constexpr int Bytes = std::max(S::Bytes, G::CompactBytes);
                    shared_kernel<S, Rows, OrderExperts, true><<<dense, S::Threads, Bytes, p.options.shared_stream>>>(
                        p, teams, workers);
                } else {
                    shared_kernel<S, 0, false, false><<<dense, S::Threads, S::Bytes, p.options.shared_stream>>>(p, teams);
                    if (auto err = hggcGetLastError(); err != hggcSuccess)
                        return err;
                    compute<Rows, false, OrderExperts, false, false><<<dense, G::Threads, G::Bytes, p.options.shared_stream>>>(
                        p, workers);
                }
            } else {
                constexpr int Bytes = std::max(S::Bytes, G::Bytes);
                shared_kernel<S, Rows, OrderExperts, false><<<dense, S::Threads, Bytes, p.options.shared_stream>>>(
                    p, teams, workers);
            }
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
        } else {
            shared_kernel<S, 0, false, false><<<dense, S::Threads, S::Bytes, p.options.shared_stream>>>(p, teams);
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
            if constexpr (!G::SplitDown || !FusedTall) {
                constexpr bool skip_refill_pack = CompactDecode && Rows >= 96;
                const int refill_blocks = (NarrowM32N128 && (Rows == 32 || Rows == 48))
                                              ? std::max(dense, budget.routed - workers) : dense;
                if constexpr (SplitCompact) {
                    if (compact_w)
                        compute<Rows, false, OrderExperts, skip_refill_pack, true><<<refill_blocks, G::Threads, G::CompactBytes, p.options.shared_stream>>>(
                            p, skip_refill_pack ? (workers | int(1u << 31)) : workers);
                    else
                        compute<Rows, false, OrderExperts, false, false><<<refill_blocks, G::Threads, G::Bytes, p.options.shared_stream>>>(
                            p, workers);
                } else {
                    compute<Rows, false, OrderExperts, skip_refill_pack, false><<<refill_blocks, G::Threads, G::Bytes, p.options.shared_stream>>>(
                        p, skip_refill_pack ? (workers | int(1u << 31)) : workers);
                }
                if (auto err = hggcGetLastError(); err != hggcSuccess)
                    return err;
            }
        }
        if (auto err = hggcEventRecord(p.options.shared_done, p.options.shared_stream); err != hggcSuccess)
            return err;
    }
    if constexpr (CompactDecode && Rows >= 96) {
        if (sep_pack) {
            const int batches = int((uint32_t(p.tokens) * (H / 256) + 31u) / 32u);
            const int cu = p.options.grids.compute_units;
            const int pblocks = std::min(batches, has_se
                ? std::min(4 * cu, std::max(cu, 4 * (2 * cu - dense)))
                : 6 * cu);
            pack_input_kernel<<<pblocks, 256, 0, side>>>(p);
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
            compute<Rows, false, OrderExperts, true, true><<<workers, G::Threads, G::CompactBytes, side>>>(p, workers | int(1u << 31));
        } else if (compact_w) {
            compute<Rows, false, OrderExperts, false, true><<<workers, G::Threads, G::CompactBytes, side>>>(p, workers);
        } else {
            compute<Rows, false, OrderExperts, false, false><<<workers, G::Threads, G::Bytes, side>>>(p, workers);
        }
    } else if constexpr (SplitCompact) {
        if (compact_w)
            compute<Rows, false, OrderExperts, false, true><<<workers, G::Threads, G::CompactBytes, side>>>(p, workers);
        else
            compute<Rows, false, OrderExperts, false, false><<<workers, G::Threads, G::Bytes, side>>>(p, workers);
    } else {
        compute<Rows, false, OrderExperts, false, false><<<workers, G::Threads, G::Bytes, side>>>(p, workers);
    }
    if (auto err = hggcGetLastError(); err != hggcSuccess)
        return err;
    if (!early_helper) {
        if (auto err = launch_helper(); err != hggcSuccess)
            return err;
    }
    if (p.options.show_occupancy) {
        std::printf("[SP MoE] tokens=%d M=%d routed_launch=%d shared_launch=%d "
                    "helper_budget=%d helper_launch=%d\n",
                    p.tokens, Rows, workers, dense, budget.helper, helper_blocks);
        std::fflush(stdout);
    }
    if (has_se)
        if (auto err = hggcStreamWaitEvent(stream, p.options.shared_done, 0); err != hggcSuccess)
            return err;
    if (auto err = hggcEventRecord(done, side); err != hggcSuccess)
        return err;
    if (auto err = hggcStreamWaitEvent(stream, done, 0); err != hggcSuccess)
        return err;
    if constexpr (CompactDecode && H % 2560 == 0) {
        if (has_se && p.tokens > 256) {
            finalize<320, true, true><<<p.tokens, 320, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 1280 == 0) {
        if (has_se && p.tokens > 128) {
            finalize<160, true, true><<<p.tokens, 160, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (G::SplitDown && FusedTall) {
        if (has_se) {
            finalize<PairThreads, true, true><<<p.tokens, PairThreads, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 2560 == 0) {
        if (has_se && p.tokens >= 128 && p.tokens < 192) {
            finalize<320, true, true><<<p.tokens, 320, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 2560 == 0) {
        if (p.tokens > 256) {
            finalize<320, true><<<p.tokens, 320, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 1280 == 0) {
        if (p.tokens >= 128 && p.tokens < 192) {
            finalize<160, true><<<p.tokens, 160, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 1024 == 0) {
        if (p.tokens > 128) {
            finalize<128, true><<<p.tokens, 128, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    // Share the owner check across ten warps when the return grid
    // can fill the compute partition, even if experts stay in input order.
    if constexpr (CanOrderExperts && CompactExperts <= 32 && H % 2560 == 0) {
        const int groups = p.tokens * (H / 2560);
        if (OrderExperts || groups >= p.options.grids.compute_units) {
            finalize<320><<<groups, 320, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    // Amortize one owner check across five warps once there are
    // enough return groups, independently of the dispatch grid.
    if constexpr (Rows == 16 && CompactDecode && H % 1280 == 0) {
        const int groups = p.tokens * (H / 1280);
        if (groups >= 32) {
            finalize<160><<<groups, 160, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    const int blocks = CompactDecode ? std::max(1, p.tokens * (H / 1024)) : p.options.grids.compute_units * 4;
    finalize<128><<<blocks, 128, 0, stream>>>(p);
    return hggcGetLastError();
}

inline hggcError_t launch(const Launch& p, hggcStream_t stream, hggcStream_t side, hggcEvent_t start,
                          hggcEvent_t done) {
    switch (routed_rows(p)) {
        case 16: return launch_roles<16>(p, stream, side, start, done);
        case 32:
            if constexpr (NarrowM32N128) {
                if (p.shared_x && p.tokens > 0 && p.tokens <= SmallShared32::M)
                    return launch_roles<32, ExpertOrder::Natural, SmallShared32>(p, stream, side, start, done);
            } else if (p.shared_x && p.tokens > 0 && p.tokens <= ShortShared::M) {
                return launch_roles<32, ExpertOrder::Natural, ShortShared>(p, stream, side, start, done);
            }
            return launch_roles<32>(p, stream, side, start, done);
        case 48:
            // Keep the routed receive pitch even for a single short SE tile.
            if (p.shared_x && p.tokens <= SharedPlan<16>::M)
                return launch_roles<48, ExpertOrder::Natural, SharedPlan<16>>(p, stream, side, start, done);
            if constexpr (NarrowMidN128 && CanOrderExperts) {
                if (p.shared_x && p.tokens > 0 && compact_routes_enabled(p))
                    return launch_roles<48, ExpertOrder::LongFirst>(p, stream, side, start, done);
            }
            return launch_roles<48>(p, stream, side, start, done);
        case 64:
            if constexpr (FewExperts) {
                if (p.shared_x && p.tokens > 0 && p.tokens <= WideShared32::M && compact_routes_enabled(p))
                    return launch_roles<64, ExpertOrder::Natural, WideShared32>(p, stream, side, start, done);
                if (p.shared_x && p.tokens <= SharedPlan<16>::M)
                    return launch_roles<64, ExpertOrder::Natural, SharedPlan<16>>(p, stream, side, start, done);
            }
            return launch_roles<64>(p, stream, side, start, done);
        case 96:
            if constexpr (CanOrderExperts) {
                if (p.tokens > 0 && compact_routes_enabled(p)) {
                    if (p.shared_x && p.tokens <= WideShared64::M)
                        return launch_roles<96, ExpertOrder::LongFirst, WideShared64>(p, stream, side, start, done);
                    if (p.shared_x && p.tokens <= WideShared128::M)
                        return launch_roles<96, ExpertOrder::LongFirst, WideShared128>(p, stream, side, start, done);
                    if (p.tokens <= SharedPlan<96>::M)
                        return launch_roles<96, ExpertOrder::LongFirst>(p, stream, side, start, done);
                    // Prefer a single SE tile whose threads can refill the M96 queue.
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
                if constexpr (DeepPipeline) {
                    if (p.tokens > 0)
                        return launch_roles<128, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
                if (p.shared_x && compact_routes_enabled(p) && p.tokens > SharedPlan<128>::M) {
                    if (p.tokens <= TallShared::M)
                        return launch_roles<128, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
                    if constexpr (UsePairedShared<128>) {
                        if (p.tokens <= PairedShared::M)
                            return launch_roles<128, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                        return launch_roles<128, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                    }
                    return launch_roles<128, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
            }
            return launch_roles<128>(p, stream, side, start, done);
        default:
            if constexpr (CanOrderExperts) {
                if constexpr (UseTallShared<192>) {
                    // Keep one SE team when the batch crosses the M128 boundary.
                    if (p.shared_x && p.tokens > SharedPlan<192>::M && p.tokens <= TallShared::M)
                        return launch_roles<192, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
                }
                if constexpr (UsePairedShared<192>) {
                    if (p.shared_x && p.tokens > TallShared::M) {
                        if (p.tokens <= PairedShared::M)
                            return launch_roles<192, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                        return launch_roles<192, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                    }
                }
                return launch_roles<192, ExpertOrder::LongFirst>(p, stream, side, start, done);
            } else {
                return launch_roles<192>(p, stream, side, start, done);
            }
    }
}

}  // namespace sp_moe

extern "C" int sp_moe_configure_partition(sp_moe::FP4GridConfig* grids, int show_log) {
    return int(sp_moe::configure_all(*grids, show_log));
}

extern "C" int fp4_fp4_sp_moe(const sp_moe::Launch* request, hggcStream_t stream,
                             hggcStream_t side, hggcEvent_t start, hggcEvent_t done) {
    return sp_moe::launch(*request, stream, side, start, done);
}
