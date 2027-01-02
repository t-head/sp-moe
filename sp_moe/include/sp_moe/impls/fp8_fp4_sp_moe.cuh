#pragma once

#include <sp_moe/scheduler/fp8_fp4_sp_moe.cuh>
#include <sp_moe/epilogue/fp8_fp4_sp_moe.cuh>
#include <sp_moe/common/block_mma.cuh>

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace sp_moe {

template <bool First, int Rows, typename Project, int Cycles, bool Coalesce = true, bool StageStore = Coalesce>
__device__ __forceinline__ void run_shared_tile(const Launch& p, int tile, int column, int tiles,
                                                uint8_t* memory, const uint32_t* ready = nullptr, uint32_t expected = 0) {
    constexpr int K = First ? H : I;
    const int base = tile * Rows;
    const int rows = min(Rows, p.tokens - base);
    const auto* a = (First ? p.shared_x : p.shared_mid) + int64_t(base) * K;
    const int task = column * Project::NWarps;
    const auto* b = (First ? p.shared_w1 : p.shared_w2) + task * (K / 32) * Project::BWords;
    auto project = [&](auto* shape) {
        using P = std::remove_pointer_t<decltype(shape)>;
        static_assert(P::Threads == Project::Threads && P::ScratchBytes <= Project::ScratchBytes);
        // Reuse the SE weights in L2 whenever multiple M tiles share the same weights.
        auto multiply = [&](auto streaming) {
            return P::template run<decltype(streaming)::value, Cycles, !First, false>(
                a, b, rows, reinterpret_cast<typename P::Stage*>(memory), ready, expected);
        };
        const auto acc = tiles > 1 ? multiply(std::false_type{}) : multiply(std::true_type{});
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

// Claim whole rows from the dispatch grid. The elected publisher also
// participates so progress never depends on a later CTA starting.
__device__ __forceinline__ void prepare_input(const Launch& p) {
    auto* local = p.peers[p.rank];
    auto* x = local + p.x_offset;
    auto* sf = reinterpret_cast<float*>(local + p.sf_offset);
    auto* counts = p.route_counts;
    const uint32_t tokens = p.tokens;
    const uint32_t warps = blockDim.x / 32;
    __shared__ uint32_t claim;
    uint32_t completed = 0;
    for (;;) {
        if (!threadIdx.x)
            claim = atomicAdd(counts, warps);
        isa::sync_tsm();
        const uint32_t first = claim;
        if (first >= tokens)
            break;
        const uint32_t row = first + threadIdx.x / 32;
        if (row < tokens) {
            const int64_t offset = int64_t(row) * H;
            quantize_row<false, H, true, true>(p.input + offset, x + offset, sf + row);
        }
        completed += min(warps, tokens - first);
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

// Give compute_mask's pack_input_kernel a short head start while keeping
// publication deadlock-free even if compute_mask is temporarily saturated.
__device__ __forceinline__ bool wait_external_pack(const Launch& p, int t) {
    __shared__ uint32_t pack_done;
    if (!t) {
        const uint32_t expected = uint32_t(p.tokens);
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
                const uint32_t expected = uint32_t(p.tokens);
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
            q.active = q.peak = q.shallow = q.w1_ticket = q.w2_ticket = q.ready = q.pull = 0;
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
        for (int row = tid / 32; row < p.tokens; row += step / 32) {
            const int64_t offset = int64_t(row) * H;
            quantize_row<false, H, true, true>(p.input + offset, src + p.x_offset + offset,
                                               reinterpret_cast<float*>(src + p.sf_offset) + row);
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
    return p.role_meta + sizeof(Queues) / sizeof(uint32_t);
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
        isa::store_bypass(p.finished_first + idx, 0u);
    }
    dispatch_sync(q, 8);
    if (tid == 0)
        isa::release_device(&q.metadata, epoch);
}

// The narrow decode grid receives full tiles from remote ranks even
// when the local batch is small. Split dense tiles into two passes per CTA.
template <int Rows, int Threads>
__device__ __forceinline__ bool striped_pull(int tiles, int total) {
    return Threads == 256 && Rows > 2 * TileM && total > tiles * TileM;
}

// Only the M16 grid uses 256 dispatch threads. Its queues read
// return_rows directly via pull_tiles when all tiles fit in the ring.
template <int Threads>
__device__ __forceinline__ bool light_pull(int tiles, int total) {
    constexpr int Warps = Threads / 32;
    return Threads == 256 && tiles <= 8 * Warps && total <= tiles * Warps;
}

// Send one packed (expert, slot) descriptor per live route.
// The sender owns a disjoint interval in each alternating bank. The first
// resident CTA to claim this epoch publishes routing metadata for all pulls.
template <int Rows, int DispatchThreads, ExpertOrder Order, int Groups>
__device__ __forceinline__ void compact_routes(const Launch& p, Queues& q) {
    constexpr int Local = CompactExperts, Peers = CompactRanks;
    constexpr bool PerWarpHist = (Peers * Local <= 512 && Local <= 32 && DispatchThreads == 512);
    const int t = threadIdx.x;
    // Initialize the exchange counters at the same barrier as the election.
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
            if (p.tokens < 64 || !wait_external_pack(p, t))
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
    const auto packet = RoutePacket::exchange<DispatchThreads, true>(p, epoch, src, sent);
    const int n = packet.size();
    // Keep the common routes in registers.
    constexpr int Cached = 4;
    const int lane_in_team = t % Team;
    const int overflow = lane_in_team + Cached * Team;
    uint32_t entries[Cached]{};
    uint32_t* const hist_bins = [&]() -> uint32_t* {
        if constexpr (PerWarpHist)
            return warp_cnt[src];
        else
            return count;
    }();
    #pragma unroll
    for (int j = 0; j < Cached; ++j) {
        const int idx = lane_in_team + j * Team;
        if (idx < n) {
            entries[j] = packet.entry(in, idx);
            atomicAdd(hist_bins + (entries[j] >> ReturnPeerShift), 1u);
        }
    }
    for (int j = overflow; j < n; j += Team)
        atomicAdd(hist_bins + (isa::load_bypass(in + j) >> ReturnPeerShift), 1u);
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
        if constexpr (DispatchThreads == 256 && Rows > 2 * TileM && Local <= 32) {
            // The narrow grid keeps experts in natural order. A short final
            // tile needs just one M panel, so reserve it for the W2 tail.
            const auto tails = __ballot_sync(0xffffffffu, rows && (rows - 1) % Rows < TileM);
            const int owner = 31 - __clz(tails | 1u);
            const uint32_t end = __shfl_sync(0xffffffffu, tiles, owner);
            if (lane == 31)
                isa::store_bypass(&q.short_end, tails ? end : tiles);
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
        if constexpr (Order != ExpertOrder::Natural && Local <= 32) {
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
    bool ordered_two_wave = false;
    if constexpr (Order != ExpertOrder::Natural && Local > 32) {
        constexpr bool long_queue = Order == ExpertOrder::LongFirst;
        const uint32_t peak = max(wave_sums[0][2], wave_sums[Waves - 1][2]);
        ordered_two_wave = long_queue || peak <= Rows;
        if (ordered_two_wave && t < Local) {
            const uint32_t my_rows = count[t];
            uint32_t before = 0, offset = 0;
            for (int j = 0; j < Local; ++j) {
                const uint32_t n = count[j];
                if ((long_queue ? n > my_rows : n < my_rows) || (n == my_rows && j < t)) {
                    before += n;
                    offset += long_queue ? (n + Rows - 1) / Rows : uint32_t(n != 0);
                }
            }
            cursor[t] = before + my_rows;
            base[t] = offset;
        }
        __syncthreads();
    }
    if (t == 0) {
        auto extra = [&](int field) {
            if constexpr (Waves == 2)
                return wave_sums[1][field];
            return 0u;
        };
        isa::store_bypass(&q.total, wave_sums[0][0] + extra(0));
        isa::store_bypass(&q.tiles, wave_sums[0][1] + extra(1));
        isa::store_bypass(&q.active, wave_sums[0][3] + extra(3));
        isa::store_bypass(&q.peak, max(wave_sums[0][2], extra(2)));
        isa::store_bypass(&q.shallow, wave_sums[0][4] | extra(4));
    }
    if (t < Local) {
        const int rows = count[t];
        const uint32_t tiles = base[t] + ((t < 32 || ordered_two_wave) ? 0 : wave_sums[0][1]);
        starts[t] = cursor[t] + ((t < 32 || ordered_two_wave) ? 0 : wave_sums[0][0]) - rows;
        cursor[t] = 0;
        base[t] = tiles;
        if (p.stats)
            p.stats[t] += rows;
        const int split = short_start<Rows>(rows);
        constexpr int Short = short_rows<Rows>;
        for (int off = 0; off < rows; off += Rows) {
            const int idx = tiles + off / Rows;
            isa::store_bypass(&p.tiles[idx].expert, t);
            const int live = off < split ? min(Rows, rows - off)
                                         : min(Short, rows - split - (off - split) / Rows * Short);
            isa::store_bypass(&p.tiles[idx].rows, live);
            if (idx < p.options.ring_rows / Rows) {
                isa::store_bypass(p.tile_ready + idx, 0u);
                isa::store_bypass(p.options.retired + 2 * idx, 0u);
                isa::store_bypass(p.options.retired + 2 * idx + 1, 0u);
                isa::store_bypass(p.finished_first + idx, 0u);
            }
        }
    }
    __syncthreads();
    // Both the tile queue and wrapped W1 pulls read return_rows directly.
    const int tiles = wave_sums[0][1] + (Waves == 2 ? wave_sums[Waves - 1][1] : 0);
    const int total = wave_sums[0][0] + (Waves == 2 ? wave_sums[Waves - 1][0] : 0);
    const bool need_index = tiles <= p.options.ring_rows / Rows && !Groups &&
                            !striped_pull<Rows, DispatchThreads>(tiles, total) &&
                            !light_pull<DispatchThreads>(tiles, total);
    auto scatter = [&](uint32_t entry, int row) {
        const int e = entry >> ReturnPeerShift;
        constexpr int Short = short_rows<Rows>;
        const int tail = max(0, row - short_start<Rows>(count[e]));
        const int dest = base[e] * Rows + row + (tail / Short) * (Rows - Short);
        if (need_index) {
            // Keep the complete return descriptor and the padded row.
            // Bit 31 is free because the workspace validates signed row indices.
            const bool last = row + 1 == count[e] || tail % Short == Short - 1;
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
    for (int j = 0; j < Cached; ++j)
        if (lane_in_team + j * Team < n)
            scatter(entries[j], atomicAdd(scat_bins + (entries[j] >> ReturnPeerShift), 1u));
    for (int j = overflow; j < n; j += Team) {
        const uint32_t entry = isa::load_bypass(in + j);
        scatter(entry, atomicAdd(scat_bins + (entry >> ReturnPeerShift), 1u));
    }
    isa::wait_stores();
    __syncthreads();
    if (t == 0)
        isa::store_bypass(&q.metadata, epoch);
}

// Each warp moves an E4M3 row and one FP32 scale. Its caller owns
// publication so several warps can share a single release operation.
template <int Rows>
__device__ __forceinline__ void pull_row(const Launch& p, int slot, int r, int block,
                                         int src, int j, bool compact) {
    const int lane = threadIdx.x % 32;
    const int dest = slot * Rows + r;
    const auto* peer = p.peers[src];
    const int token = j / TopK;
    constexpr int Vectors = H / 16;
    const auto* x = reinterpret_cast<const uint4*>(peer + p.x_offset) + int64_t(token) * Vectors;
    auto* out = reinterpret_cast<uint4*>(p.grouped_x) + int64_t(dest) * Vectors;
    const auto* sf = reinterpret_cast<const float*>(peer + p.sf_offset);
    const float scale = lane == 0 ? isa::load_bypass(sf + token) : 0.f;
    // Issue up to 8 512B vector loads per pass (single pass for H=4096, two passes
    // for H=5120) while keeping dispatch VGPRs <= 64 (4 CTAs/CU). Store scale after
    // the first load pass so remote scale latency overlaps with the payload transfer.
    constexpr int Chunks = (Vectors + 31) / 32;
    constexpr int Step = Chunks <= 8 ? Chunks : (Chunks + 1) / 2;
    const bool local_peer = isa::first_lane(src) == p.rank;
    for (int base_k = 0; base_k < Chunks; base_k += Step) {
        uint4 data[Step];
        #pragma unroll
        for (int i = 0; i < Step; ++i) {
            const int k = base_k + i;
            if (k < Chunks && k * 32 + lane < Vectors) {
                if constexpr (CompactDecode)
                    data[i] = comm::load_peer(x + k * 32 + lane, local_peer);
                else
                    data[i] = isa::load_bypass(x + k * 32 + lane);
            }
        }
        if (base_k == 0 && lane == 0) {
            isa::store_bypass(p.grouped_sf + dest, scale);
            if (!compact)
                isa::store_bypass(p.return_rows + block * Rows + r, encode_return_row(src, j));
        }
        #pragma unroll
        for (int i = 0; i < Step; ++i) {
            const int k = base_k + i;
            if (k < Chunks && k * 32 + lane < Vectors) {
                if constexpr (CompactDecode)
                    isa::store_bulk(out + k * 32 + lane, data[i]);
                else
                    isa::store_bypass(out + k * 32 + lane, data[i]);
            }
        }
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
// Each CTA copies interleaved stripes of one tile. Even an empty
// stripe contributes its credit, so the final count is exactly Rows.
template <int Rows, int Threads, int Groups>
__device__ __forceinline__ void pull_tiles(const Launch& p, Queues& q, int tiles, int blocks) {
    static_assert(Rows % Groups == 0);
    constexpr int Warps = Threads / 32;
    // With one CTA per tile, CTAs can stride over tiles without claiming tickets.
    __shared__ int job;
    const int limit = tiles * Groups;
    int start = int(blockIdx.x);
    if constexpr (Groups > 1) {
        if (!threadIdx.x)
            job = int(atomicAdd(&q.pull, 1u));
        isa::sync_tsm();
    }
    int ticket = Groups > 1 ? job : start;
    while (ticket < limit) {
        const int tile = ticket / Groups;
        const int rows = isa::load_bypass(&p.tiles[tile].rows);
        const int base0 = (ticket % Groups) * Warps;
        if (base0 < rows) {
            for (int row = base0 + int(threadIdx.x / 32); row < rows; row += Warps * Groups) {
                const uint32_t desc = isa::load_bypass(p.return_rows + tile * Rows + row);
                pull_row<Rows>(p, tile, row, tile, desc >> ReturnPeerShift, desc & ReturnSlotMask, true);
            }
            isa::wait_stores();
        }
        __syncthreads();
        if (!threadIdx.x) {
            publish_pull<Groups == 1>(p, q, tile, Rows / Groups, base0 < rows);
            if constexpr (Groups > 1)
                job = int(atomicAdd(&q.pull, 1u));
        }
        if constexpr (Groups > 1) {
            isa::sync_tsm();
            ticket = job;
        } else {
            start += blocks;
            ticket = start;
        }
    }
}

__device__ __forceinline__ uint32_t route_descriptor(const Launch& p, uint32_t epoch, int expert, int row) {
    const int lo = expert * p.ranks;
    int src = 0;
    while (row >= int(isa::load_bypass(p.route_counts + lo + src)))
        ++src;
    const uint32_t pos = isa::load_bypass(p.route_counts + Experts + lo + src) + uint32_t(row);
    const int j = isa::load_bypass(route_bank(p, p.rank, src, epoch) + 2 * (Experts / p.ranks) + pos);
    return encode_return_row(src, j);
}

// The row queue credits any padding to the final live row. Both queues
// release W1 only after the corresponding stores have drained.
template <int Height, int DispatchThreads = dispatch_threads<Height>, ExpertOrder Order = ExpertOrder::Natural>
__global__ __launch_bounds__(DispatchThreads, DispatchThreads == 512 ? 4 : 1) void dispatch(Launch p, int blocks) {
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

    const int lane = threadIdx.x % 32;
    const int warp = (blockIdx.x * DispatchThreads + threadIdx.x) / 32;
    const int local = Experts / p.ranks;
    const int ring = p.options.ring_rows / Rows;
    const int tiles = int(isa::load_bypass(&q.tiles));
    const int total = int(isa::load_bypass(&q.total));
    // A graph replay can defer the routed grid until dispatch exits.
    // Only fill the first generation here, without waiting for a W1 retirement.
    if (compact && tiles > ring)
        return pull_tiles<Rows, DispatchThreads, 1>(p, q, ring, gridDim.x);
    if constexpr (CompactDecode && Height == 16 && DispatchThreads == 256) {
        // With more experts than lanes, spread the row queue across the
        // full grid once an average tile can occupy half a CTA of pulls.
        constexpr int Warps = DispatchThreads / 32;
        constexpr int SparseRows = CompactExperts > 32 ? Warps / 2 : 2;
        if (int64_t(total) > int64_t(tiles) * SparseRows)
            blocks = gridDim.x;
        if (int(blockIdx.x) >= blocks)
            return;
        if constexpr (Rows > 2 * TileM) {
            if (compact && striped_pull<Rows, DispatchThreads>(tiles, total))
                return pull_tiles<Rows, DispatchThreads, Rows / (2 * Warps)>(p, q, tiles, blocks);
        }
        if (compact && light_pull<DispatchThreads>(tiles, total))
            return pull_tiles<Rows, DispatchThreads, 1>(p, q, tiles, blocks);
    }
    if constexpr (CompactDecode && Groups != 0) {
        if (compact)
            return pull_tiles<Rows, DispatchThreads, Groups>(p, q, tiles, blocks);
    }
    const auto* ends = expert_ends(p);
    int e = 0;
    // The non-compact row queue is in tile order, so each warp can
    // stop at the first row outside the initial ring.
    for (int step = 0;; ++step) {
        const int i = warp + step * blocks * (DispatchThreads / 32);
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
            if (block >= ring)
                break;
            const uint32_t desc = route_descriptor(p, epoch, e, row);
            src = desc >> ReturnPeerShift;
            j = desc & ReturnSlotMask;
            last = i + 1 == int(isa::load_bypass(ends + e));
        }
        pull_row<Rows>(p, block, r, block, src, j, compact);
        isa::wait_stores();
        __syncwarp();
        if (!lane)
            publish_pull(p, q, block, last ? Rows - r : 1u, true);
    }
}

namespace mma {

// Expand 8 sign-interleaved E2M1 nibbles into two E5M2 MMA B words via VALU prmt.b32.
// With E8M0 rebased to s in [0, 26], every nonzero E2M1 * 2^(s - 13) is a normal E5M2
// value and -0.0 maps bit-exact to 0x80.
__device__ __forceinline__ uint2 expand_mxfp4(uint32_t packed, uint32_t lo, uint32_t hi) {
    uint32_t selectors, upper_signs, upper_selectors;
    asm("and.b32 %0, %3, 0x77777777; shl.b32 %1, %3, 4; shr.u32 %2, %0, 16;"
        : "=&r"(selectors), "=&r"(upper_signs), "=r"(upper_selectors)
        : "r"(packed));
    uint32_t first, second;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(first) : "r"(lo), "r"(hi), "r"(selectors));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(second) : "r"(lo), "r"(hi), "r"(upper_selectors));
    return {first | (packed & 0x80808080u), second | (upper_signs & 0x80808080u)};
}

__device__ __forceinline__ uint4 decode_n16_k32(uint32_t c0, uint32_t c1,
                                                uint32_t d0, uint32_t d1,
                                                uint32_t base_lo, uint32_t base_hi) {
    const uint2 p0 = expand_mxfp4(c0, base_lo + d0 * 0x04040400u, base_hi + d0 * 0x04040404u);
    const uint2 p1 = expand_mxfp4(c1, base_lo + d1 * 0x04040400u, base_hi + d1 * 0x04040404u);
    return {p0.x, p0.y, p1.x, p1.y};
}

// Unified WideM WarpN=32 (MWarps=1, NWarps=N/32, NPanels=2) K128 VALU prmt.b32 projection.
// Each warp owns 2 N16 panels (32 cols) and all M/16 row panels, eliminating redundant
// weight decoding across M-warps and using a 2-slot A fragment ring to stay 0-spill up to M=192.
template <int M, int N, int KBytes, int StageCount, int AStride, bool CompactStage = true>
struct FP8FP4Project {
    static constexpr int MPanels = M / 16;
    static constexpr int MWarps = 1;
    static constexpr int NWarps = N / 32;
    static constexpr int NPanels = 2;
    static constexpr int Threads = NWarps * 32;
    static constexpr int Chunk = 128;
    static constexpr int Slices = Chunk / 64;
    static constexpr int Pairs = N / 128;
    static constexpr int BWords = 128;
    static constexpr int KGroups = KBytes / Chunk;
    static constexpr int Stages = StageCount <= KGroups + 1 ? StageCount : KGroups + 1;
    static_assert(M % 16 == 0 && N % 128 == 0 && KBytes % Chunk == 0);

    struct Result {
        Accumulator block[MPanels][NPanels];
    };
    using Atom = MmaAtom<false, true>;

    struct alignas(128) Stage {
        uint8_t a[M * Chunk];
        uint4 packets[Pairs * 2 * Slices * MXWeightWords<CompactStage>];
    };
    static constexpr int PipelineBytes = sizeof(Stage) * Stages;
    static constexpr int StagedReturnBytes = M * N * int(sizeof(bf16));
    static constexpr int ScratchBytes = PipelineBytes > StagedReturnBytes ? PipelineBytes : StagedReturnBytes;

    template <bool Compact, bool LatePrefetch, class Prefetch>
    __device__ __forceinline__ static Result run(const uint8_t* a, const uint4* b, int rows, Stage* stages,
                                                const uint32_t* ready, uint32_t epoch, bool invalidate_ready,
                                                uint32_t origin, Prefetch prefetch) {
        static_assert(!CompactStage || Compact);
        constexpr int weight_words = MXWeightWords<Compact>;
        constexpr int PacketWords = 2 * Slices * weight_words;
        constexpr int WWidth = Compact ? 64 : copy_width<PacketWords>;
        constexpr uint32_t StageBytes = sizeof(Stage);
        using Activation = copy::ActivationCopy<M, Chunk, AStride, M, false, KGroups>;
        const int warp = int(isa::first_lane(threadIdx.x / 32));
        const int lane = threadIdx.x % 32;
        const int pair_id = warp / 4;
        const int sub_warp = warp % 4;
        const int stripe = sub_warp / 2;
        const int n_off = (sub_warp % 2) * 2;

        a = uniform_address(a);
        b = uniform_address(b);
        rows = isa::first_lane(rows);
        const uint32_t base_lo = isa::first_lane(Compact ? (0x0a080400u + origin * 0x04040400u) : 0x0a080400u);
        const uint32_t base_hi = isa::first_lane(Compact ? (0x12100e0cu + origin * 0x04040404u) : 0x12100e0cu);
        auto* storage_u8 = reinterpret_cast<uint8_t*>(stages);

        auto issue_at = [&](int k, uint32_t stage_b, auto wait_first) {
            auto& stage = *reinterpret_cast<Stage*>(storage_u8 + stage_b);
            if (warp > 0 && warp <= Pairs)
                copy::WeightCopy<PacketWords, KGroups, WWidth, true>::issue(stage.packets, b, warp - 1, k);
            if constexpr (decltype(wait_first)::value)
                isa::schedule_boundary();
            if (warp == 0) {
                if constexpr (decltype(wait_first)::value) {
                    if (invalidate_ready)
                        wait_tile<true>(ready, epoch);
                    else
                        wait_tile<false>(ready, epoch);
                }
                Activation::issue(stage, a, nullptr, rows, k);
            }
            isa::commit_group();
        };

        Result result{};
        constexpr int Ahead = Stages - 1;
        static_assert(Ahead >= 1 && Ahead <= KGroups);
        issue_at(0, 0u, std::true_type{});
        #pragma unroll
        for (int k = 1; k < Ahead; ++k)
            issue_at(k, uint32_t(k) * StageBytes, std::false_type{});

        const uint32_t a_base16 = isa::first_lane(uint32_t(__cvta_generic_to_shared(&stages[0].a[0])) >> 4);
        const auto* pair_base0 = reinterpret_cast<const uint8_t*>(stages[0].packets + pair_id * PacketWords);
        const int r_idx = stripe * 8 + (lane >> 2);

        auto compute_at = [&](uint32_t sb) {
            const auto* packet = reinterpret_cast<const uint4*>(pair_base0 + sb);
            const uint32_t a_k16 = isa::first_lane(a_base16 + (sb >> 4));
            #pragma unroll
            for (int sl = 0; sl < Slices; ++sl) {
                const auto* pkt = packet + sl * 2 * weight_words;
                const auto* bp = pkt + stripe * BWords + n_off * 32 + lane;
                const auto* scales = reinterpret_cast<const uint32_t*>(pkt + 2 * BWords);
                uint32_t cd = 0u;
                uint2 sc2{};
                if constexpr (Compact)
                    cd = scales[r_idx] >> ((sub_warp & 1) * 16);
                else
                    sc2 = reinterpret_cast<const uint2*>(scales)[r_idx * 2 + (sub_warp & 1)];
                auto get_d = [&](int n_idx, int k, int nh) -> uint32_t {
                    if constexpr (Compact)
                        return (cd >> (n_idx * 8 + k * 4 + nh * 2)) & 3u;
                    const uint32_t w = n_idx ? sc2.y : sc2.x;
                    return (w >> (k * 16 + nh * 8)) & 0xffu;
                };

                if constexpr (MPanels >= 12) {
                    // On M=192 (192 live acc VGPRs), fetch uint2 codes per K32 half on demand
                    // to keep peak VGPRs <= 248 with zero spills and pipelined tsm.ld.swzl.
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const uint32_t a_sl16 = a_k16 + uint32_t((sl * 64 + k * 32) >> 4);
                        uint4 av0 = isa::matrix_fragment_addr16<Chunk>(a_sl16);
                        const uint2 c0 = reinterpret_cast<const uint2*>(bp)[k];
                        const uint2 c1 = reinterpret_cast<const uint2*>(bp + 32)[k];
                        const uint4 bv0 = decode_n16_k32(c0.x, c0.y, get_d(0, k, 0), get_d(0, k, 1), base_lo, base_hi);
                        const uint4 bv1 = decode_n16_k32(c1.x, c1.y, get_d(1, k, 0), get_d(1, k, 1), base_lo, base_hi);
                        uint4 av1;
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < MPanels; ++m) {
                            if (m + 1 < MPanels) {
                                uint4& nxt = (m & 1) ? av0 : av1;
                                nxt = isa::matrix_fragment_addr16<Chunk>(a_sl16 + uint32_t(((m + 1) * 16 * Chunk) >> 4));
                            }
                            const uint4& cur = (m & 1) ? av1 : av0;
                            Atom::fma(result.block[m][0], cur, bv0, 0, 0, 0, 0);
                            Atom::fma(result.block[m][1], cur, bv1, 0, 0, 0, 0);
                        }
                    }
                } else {
                    const uint4 c0 = bp[0];
                    const uint4 c1 = bp[32];
                    auto dec_u4 = [&](const uint4& cw, int n_idx, int k) -> uint4 {
                        const uint32_t w0 = k ? cw.z : cw.x;
                        const uint32_t w1 = k ? cw.w : cw.y;
                        return decode_n16_k32(w0, w1, get_d(n_idx, k, 0), get_d(n_idx, k, 1), base_lo, base_hi);
                    };
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const uint32_t a_sl16 = a_k16 + uint32_t((sl * 64 + k * 32) >> 4);
                        uint4 av0 = isa::matrix_fragment_addr16<Chunk>(a_sl16);
                        const uint4 bv0 = dec_u4(c0, 0, k);
                        const uint4 bv1 = dec_u4(c1, 1, k);
                        uint4 av1;
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int m = 0; m < MPanels; ++m) {
                            if (m + 1 < MPanels) {
                                uint4& nxt = (m & 1) ? av0 : av1;
                                nxt = isa::matrix_fragment_addr16<Chunk>(a_sl16 + uint32_t(((m + 1) * 16 * Chunk) >> 4));
                            }
                            const uint4& cur = (m & 1) ? av1 : av0;
                            Atom::fma(result.block[m][0], cur, bv0, 0, 0, 0, 0);
                            Atom::fma(result.block[m][1], cur, bv1, 0, 0, 0, 0);
                        }
                    }
                }
            }
        };

        constexpr int Step = Stages;
        constexpr int Steady = (KGroups - Ahead) / Step * Step;
        #pragma unroll 1
        for (int base = 0; base < Steady; base += Step) {
            #pragma unroll
            for (int sl = 0; sl < Step; ++sl) {
                isa::wait_group<Ahead - 1>();
                isa::sync_tsm();
                issue_at(base + sl + Ahead, uint32_t((sl + Ahead) % Stages) * StageBytes, std::false_type{});
                compute_at(uint32_t(sl) * StageBytes);
            }
        }
        #pragma unroll 1
        for (int k = Steady; k < KGroups; ++k) {
            if (k + Ahead <= KGroups)
                isa::wait_group<Ahead - 1>();
            else
                isa::wait_all();
            isa::sync_tsm();
            if (k + Ahead < KGroups)
                issue_at(k + Ahead, uint32_t((k + Ahead) % Stages) * StageBytes, std::false_type{});
            if constexpr (!LatePrefetch) {
                if (k == Steady)
                    prefetch();
            }
            compute_at(uint32_t(k % Stages) * StageBytes);
        }
        if constexpr (LatePrefetch)
            prefetch();
        return result;
    }
};

}  // namespace mma

// Routed and shared compute
template <int Rows, bool CompactStage = true>
struct TileGeometry {
    static constexpr int TileMVal = slot_rows<Rows>;
    static constexpr int N = tile_n<Rows>;
    // M48 (45.6 KiB -> 4 CTAs/CU) and large-expert M16 (28.9 KiB -> 8 CTAs/CU) jump a full
    // occupancy tier with 2 stages so expert sets fit in fewer waves; small-expert M16 keeps
    // 3 stages for deeper pipeline overlap on latency-bound low-T batches.
    static constexpr int Stages = (Rows == 48 || (Rows == 16 && CompactExperts >= 32)) ? 2 : 3;
    // Shorten the live projection without changing the dispatch pitch,
    // ready credits or number of cooperating warps. Keep M16 at 2 heights (16 & slot_rows)
    // to minimize code size and keep high CTA occupancy.
    static constexpr int ShortRows = Rows == 16 ? 16 :
                                     Rows == 192 ? 128 : Rows - 16 * (Rows > 80 ? 2 : 1);
    // The W2 input reuses the BF16 W1 row and its double-byte pitch.
    template <int M, bool First>
    using Project = mma::FP8FP4Project<M, N, First ? H : I, Stages, First ? H : 2 * I, CompactStage>;
    using Gate = Project<TileMVal, true>;
    using Down = Project<TileMVal, false>;
    static constexpr int Threads = Gate::Threads;
    static constexpr int Bytes = std::max(Gate::ScratchBytes, Down::ScratchBytes);
};

template <int Height, int Width, int Panels, int Stages, int Unroll, int CustomPacketWidth = -1>
struct SharedGeometry {
    static constexpr int M = Height;
    static constexpr int N = Width;
    static constexpr int Cycles = Unroll;
    // M64 N128 streams 512B weight rows; PairedShared (M256 N128), other
    // four-panel N128 tiles, and M128 N256 stream 64B weight rows.
    static constexpr int PacketWidth = CustomPacketWidth >= 0 ? CustomPacketWidth :
                                       (N == 128 && Panels == 4)
                                           ? (Height == 64 ? 512 : 64)
                                           : (N == 256 && Height == 128 && Panels == 4 ? 64 : 0);
    using SharedGate = mma::DenseProject<M, N, H, Stages, Panels, PacketWidth>;
    using SharedDown = mma::DenseProject<M, N, I, Stages, Panels, PacketWidth>;
    static constexpr int Threads = SharedGate::Threads;
    static constexpr int Bytes = std::max(SharedGate::ScratchBytes, SharedDown::ScratchBytes);
};

// Match SE occupancy to routed occupancy: M16 uses 4-stage M32 N128,
// M32/M48/M64 run 3-4 CTAs/CU via compact 3-stage M64 N256 (60 KiB TSM, 256t, InlineRefill=true);
// M80..M192 use 4-stage M128 N256.
template <int Rows>
using SharedPlan = std::conditional_t<Rows == 16, SharedGeometry<32, 128, 2, 4, 1>,
                   std::conditional_t<Rows <= 64, SharedGeometry<64, 256, 2, 3, 1>,
                                                  SharedGeometry<128, 256, 4, 4, 2>>>;

// M16 can reuse its short SE grid for deep receive queues.
using ShortShared = SharedGeometry<16, 128, 1, 2, 1>;
template <int Rows>
constexpr bool ShortRefill = Rows == 16 && slot_rows<Rows> > 2 * Rows;

using WideShared = SharedGeometry<64, 128, 4, 3, 1>;
using TallShared = SharedGeometry<192, 128, 4, 3, 1>;
using PairedShared = SharedGeometry<256, 128, 4, 4, 2>;
using CachedPairedShared = SharedGeometry<256, 128, 4, 4, 2, 256>;

template <int Rows, typename Plan>
constexpr bool InlineRefill = (Rows >= 32 && Rows <= 192) &&
                              Plan::Threads == TileGeometry<Rows>::Threads;

template <int Height, bool First, int ProjectRows = slot_rows<Height>, bool CompactOnly = true>
__device__ __forceinline__ void project_tile(const Launch& p, int idx, int col, const Tile& tile, uint8_t* memory) {
    constexpr int Rows = slot_rows<Height>;
    using G = TileGeometry<Height, CompactOnly>;
    using P = typename G::template Project<ProjectRows, First>;
    static_assert(P::Threads == G::Threads && P::ScratchBytes <= G::Bytes);
    constexpr int K = First ? H : I;
    constexpr int Columns = (First ? 2 * I : H) / G::N;
    const int ring = p.options.ring_rows / Rows;
    const int slot = idx % ring;
    const int gen = idx / ring;
    const int base = slot * Rows;
    const auto* a = (First ? p.grouped_x : p.mid) + int64_t(base) * (First ? H : 2 * I);
    const auto* weights = First ? p.w1 : p.w2;
    const bool compact = First ? p.options.w1_compact : p.options.w2_compact;
    // Only the activation warp waits for this tile. Other warps may
    // prefetch the first weight packets while dispatch or quantization runs.
    const uint32_t* ready = (First ? p.tile_ready : p.finished_first) + slot;
    RowScales<P::MPanels> scales;
    constexpr bool Staged = !First;
    constexpr bool Early = !First && CacheReturnPeers;
    uint32_t descriptor = 0;
    uint64_t peer = 0;
    auto prefetch = [&]() {
        scales.load((First ? p.grouped_sf : p.mid_sf) + base, First ? p.options.w1_inv_scale : p.options.w2_inv_scale,
                    tile.rows, 0, threadIdx.x % 32);
        if constexpr (Staged) {
            // Contiguous dynamic per-warp row slicing matches routed_staged_store.
            constexpr int Warps = P::Threads / 32;
            const int lane = threadIdx.x % 32;
            const int rpw = (tile.rows + Warps - 1) / Warps;
            const int row = int(threadIdx.x / 32) * rpw + lane;
            descriptor = isa::load_bypass(p.return_rows + idx * Rows + min(row, tile.rows - 1));
            if constexpr (Early)
                peer = reinterpret_cast<uint64_t>(p.peers[lane < p.ranks ? lane : 0] + p.return_offset);
        }
    };
    auto project = [&](auto narrow) {
        constexpr bool Narrow = decltype(narrow)::value;
        constexpr int N = Columns * G::N;
        constexpr int Words = mma::MXWeightWords<Narrow>;
        constexpr int64_t ColumnWords = int64_t(G::N / 64) * (K / 64) * Words;
        constexpr int64_t ExpertWords = Narrow ? compact_expert_bytes(N, K) / sizeof(uint4)
                                               : Columns * ColumnWords;
        const auto* expert = weights + tile.expert * ExpertWords;
        uint32_t origin = 0;
        if constexpr (Narrow) {
            const auto* origins = reinterpret_cast<const uint32_t*>(expert + Columns * ColumnWords);
            const int warp_n = threadIdx.x / 32;
            origin = isa::load_bypass(origins + (col * P::NWarps + warp_n) / 4);
        }
        return P::template run<Narrow, P::MPanels >= 8>(
            a, expert + col * ColumnWords, tile.rows, reinterpret_cast<typename P::Stage*>(memory),
            ready, uint32_t(gen + 1) * (First ? Rows : 1), gen > 0, origin, prefetch);
    };
    auto acc = [&]() {
        if constexpr (CompactOnly)
            return project(std::true_type{});
        else
            return compact ? project(std::true_type{}) : project(std::false_type{});
    }();
    if constexpr (First) {
        if (gen) {
            if (!threadIdx.x)
                mma::wait_tile<false>(p.options.retired + 2 * slot + 1, gen * (H / G::N));
            __syncthreads();
        }
        store_gate<P>(p, acc, tile.rows, base, col, scales);
    } else {
        scale_down<P>(acc, scales);
        routed_staged_store<ProjectRows, G::N, P>(p, acc, tile.rows, col, memory, descriptor, peer);
    }
}

template <typename G>
constexpr int shared_columns = std::max(std::max(2 * I, H) / G::N,
                                        (G::M + G::Threads / 32 - 1) / (G::Threads / 32));

enum class Refill { None, Pending, Active };

template <int Height, bool Assist, bool OrderExperts, bool SkipEntryAcq = false, bool CompactOnly = true>
__device__ __forceinline__ void compute_queue(const Launch& p, int workers, Refill refill);

template <typename G, int RefillRows = 0, bool RefillOrder = false>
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
    if (width <= Gates) {
        // N-major sweep keeps each column's SE weights hot in L2 across M tiles.
        for (int c = column; c < Gates; c += width) {
            for (int k = 0; k < count; ++k) {
                run_shared_tile<true, G::M, typename G::SharedGate, G::Cycles, Coalesce, StageStore>(
                    p, team + k * teams, c, count, memory);
                isa::sync_tsm();
            }
        }
        isa::wait_stores();
        __syncthreads();
    } else {
        for (int j = column; j < count * Gates; j += width) {
            run_shared_tile<true, G::M, typename G::SharedGate, G::Cycles, Coalesce, StageStore>(
                p, team + (j / Gates) * teams, j % Gates, count, memory);
            isa::sync_tsm();
        }
        isa::wait_stores();
        __syncthreads();
    }
    const int gate_workers = width <= Gates ? width : min(width, count * Gates);
    if (column < gate_workers && !threadIdx.x)
        atomicAdd(q.se_gate_done + team, 1u);
    const int last = team + (count - 1) * teams;
    const int rows = (count - 1) * G::M + min(G::M, p.tokens - last * G::M);
    const int producers = min(width, (rows + Warps - 1) / Warps);
    // Start with CTAs that skipped the last partial gate wave.
    const int tail = (width <= Gates ? Gates : count * Gates) % width;
    const int producer = column >= tail ? column - tail : column + width - tail;
    if (producer < producers) {
        if (!threadIdx.x)
            mma::wait_tile<false>(q.se_gate_done + team, gate_workers);
        __syncthreads();
        for (int row = producer * Warps + threadIdx.x / 32; row < rows; row += producers * Warps) {
            const int tile = team + (row / G::M) * teams;
            const int r = tile * G::M + row % G::M;
            quantize_row<true>(p.shared_act + int64_t(r) * I, p.shared_mid + int64_t(r) * I, p.shared_mid_sf + r);
        }
        isa::wait_stores();
        __syncthreads();
        if (!threadIdx.x)
            atomicAdd(q.se_quant_done + team, 1u);
    }
    // Let weight loads run while the activation loader waits for its team on the first tile.
    if (width <= Down) {
        for (int c = column; c < Down; c += width) {
            for (int k = 0; k < count; ++k) {
                run_shared_tile<false, G::M, typename G::SharedDown, 1, Coalesce, StageStore>(
                    p, team + k * teams, c, count, memory, q.se_quant_done + team, producers);
                isa::sync_tsm();
            }
        }
    } else {
        for (int j = column; j < count * Down; j += width) {
            run_shared_tile<false, G::M, typename G::SharedDown, 1, Coalesce, StageStore>(
                p, team + (j / Down) * teams, j % Down, count, memory, q.se_quant_done + team, producers);
            isa::sync_tsm();
        }
    }
    if constexpr (RefillRows > 0) {
        compute_queue<RefillRows, false, RefillOrder, true>(p, workers, Refill::Active);
    }
}

// W1 tickets are issued in tile-major order. Column zero is always
// claimed before any consumer of the same tile, and all readers of the
// previous generation have been issued before it can wait for them.
template <int Rows, int Columns>
__device__ __forceinline__ void refill_input(const Launch& p, int idx, int ring) {
    const int slot = idx % ring, gen = idx / ring;
    if (!threadIdx.x)
        mma::wait_tile<false>(p.options.retired + 2 * slot, gen * Columns);
    __syncthreads();
    const int rows = isa::load_bypass(&p.tiles[idx].rows);
    const bool compact = compact_routes_enabled(p);
    for (int r = threadIdx.x / 32; r < rows; r += blockDim.x / 32) {
        uint32_t desc;
        if (compact) {
            desc = isa::load_bypass(p.return_rows + idx * Rows + r);
        } else {
            const int e = isa::load_bypass(&p.tiles[idx].expert);
            const int start = isa::load_bypass(expert_ends(p) + Experts / p.ranks + e);
            desc = route_descriptor(p, isa::load_bypass(&queues(p).metadata), e, (idx - start) * Rows + r);
        }
        pull_row<Rows>(p, slot, r, idx, desc >> ReturnPeerShift, desc & ReturnSlotMask, compact);
    }
    isa::wait_stores();
    __syncthreads();
    if (!threadIdx.x)
        isa::store_bypass(p.tile_ready + slot, uint32_t(gen + 1) * Rows);
}

template <int Height, bool Assist, bool OrderExperts, bool SkipEntryAcq, bool CompactOnly>
__device__ __forceinline__ void compute_queue(const Launch& p, int workers, Refill refill) {
    constexpr int Rows = slot_rows<Height>;
    constexpr int L1 = 2 * I / tile_n<Height>, L2 = H / tile_n<Height>;
    constexpr int ShortRows = TileGeometry<Height>::ShortRows;
    extern __shared__ __align__(128) uint8_t memory[];
    __shared__ uint32_t ticket;
    __shared__ Schedule plan;
    __shared__ int short_tile;
    __shared__ bool last;
    auto& q = queues(p);
    if constexpr (!SkipEntryAcq)
        trace_unit(p, Assist ? 4 : 1);
    if (!threadIdx.x) {
        if constexpr (!SkipEntryAcq)
            (void)isa::acquire_device(&q.metadata);
        mma::wait_tile<false>(&q.metadata, next_epoch(p));
        plan = schedule<Height, OrderExperts>(p, q, workers);
        if constexpr (ShortRefill<Height>) {
            // Keep the dependency order for interleaved and ring-reuse queues.
            short_tile = plan.tiles - 1;
            if (plan.first == plan.tiles * L1 && plan.tiles <= p.options.ring_rows / Rows && plan.tiles * L1 > 3 * workers &&
                compact_routes_enabled(p))
                short_tile = int(isa::load_bypass(&q.short_end)) - 1;
        }
    }
    __syncthreads();
    const int ring = p.options.ring_rows / Rows;
    // Small projections can keep the descriptor live across the height
    // selection. On taller tiles, load it inside the selected projection
    // to avoid extending live ranges through the larger accumulator loop.
    constexpr bool CacheTile = Rows <= 48;
    auto load_tile = [&](int idx) {
        return Tile{isa::load_bypass(&p.tiles[idx].expert), isa::load_bypass(&p.tiles[idx].rows)};
    };
    auto tile_rows = [&](int idx, const Tile& tile) {
        return CacheTile ? tile.rows : isa::load_bypass(&p.tiles[idx].rows);
    };
    auto project = [&](auto pass, int idx, int col) {
        constexpr bool First = decltype(pass)::value;
        const Tile tile = CacheTile ? load_tile(idx) : Tile{};
        auto run = [&](auto height) {
            project_tile<Height, First, decltype(height)::value, CompactOnly>(
                p, idx, col, CacheTile ? tile : load_tile(idx), memory);
        };
        const int live = ShortRows < Rows ? tile_rows(idx, tile) : Rows;
        // A busy sender can receive very few tokens. Keep its M80 slot
        // and ready credits, but compute just one panel when it fits.
        if constexpr (Height == 80 || (Height == 16 && ShortRows > 16)) {
            if (live <= 16) {
                run(std::integral_constant<int, 16>{});
                return tile;
            }
        }
        if constexpr (Height == 192) {
            if (live <= 32) {
                run(std::integral_constant<int, 32>{});
                return tile;
            }
            if (live <= 64) {
                run(std::integral_constant<int, 64>{});
                return tile;
            }
            if (live <= 128) {
                run(std::integral_constant<int, 128>{});
                return tile;
            }
            run(std::integral_constant<int, 192>{});
            return tile;
        }
        if (ShortRows < Rows && live <= ShortRows)
            run(std::integral_constant<int, ShortRows>{});
        else
            run(std::integral_constant<int, Rows>{});
        return tile;
    };
    const bool reuse = plan.tiles > ring;
    if (!plan.tiles || ((Assist || refill == Refill::Active) && reuse))
        return;
    const uint32_t total = plan.tiles * (L1 + L2);
    // Spread a partial third wave across fewer workers while preserving
    // the full compute grid for heavy incoming traffic.
    if constexpr (Height == 16 && CompactDecode) {
        const int wave_ctas = workers + p.options.grids.tiles[0].helper;
        if (p.shared_x && refill == Refill::None && !reuse && total > 2 * wave_ctas && total <= 3 * wave_ctas) {
            workers -= min(workers / 5, wave_ctas - ceil_div(total, 3));
            if (!Assist && int(blockIdx.x) >= workers)
                return;
        }
    }
    const uint32_t w1_count = plan.tiles * L1;
    if (blockIdx.x >= w1_count)
        return;
    bool take_down = false;
    bool drained = false;
    for (;;) {
        if (!threadIdx.x) {
            uint32_t n = atomicAdd(take_down ? &q.w2_ticket : &q.w1_ticket, 1u);
            if (!take_down && n >= w1_count) {
                n = atomicAdd(&q.w2_ticket, 1u);
                drained = take_down = true;
            }
            ticket = take_down ? w1_count + n : n;
            // Each early W2 claim follows a distinct W1 claim after the
            // dependency lead. Alternate promptly when slots must be reused.
            const bool eligible = !plan.columns_first && n + 1 >= uint32_t(plan.first) &&
                                  (reuse || L1 > L2 || !(n & 1u));
            take_down = drained || (!take_down && eligible);
        }
        isa::sync_tsm();
        if (ticket >= total)
            break;
        if (ticket < w1_count) {
            const int job = int(ticket);
            const int idx = job / L1, col = job % L1;
            const int slot = idx % ring;
            if constexpr (!Assist && !SkipEntryAcq) {
                if (idx >= ring && !col)
                    refill_input<Rows, L1>(p, idx, ring);
            }
            const Tile tile = project(std::true_type{}, idx, col);
            isa::wait_stores();
            __syncthreads();
            if (!threadIdx.x) {
                const uint32_t prior = atomicAdd(p.options.retired + 2 * slot, 1u);
                last = prior + 1 == uint32_t((idx / ring + 1) * L1);
                if (last && p.options.placement)
                    atomicAdd(&q.ready, 1u);
            }
            isa::sync_tsm();
            if (last) {
                const int rows = tile_rows(idx, tile);
                for (int r = threadIdx.x / 32; r < rows; r += blockDim.x / 32) {
                    const int row = slot * Rows + r;
                    auto* mid = p.mid + int64_t(row) * 2 * I;
                    quantize_row<false>(reinterpret_cast<const bf16*>(mid), mid, p.mid_sf + row, p.options.fast_math);
                }
                isa::wait_stores();
                __syncthreads();
                if (!threadIdx.x)
                    isa::store_bypass(p.finished_first + slot, uint32_t(idx / ring + 1));
            }
        } else {
            const int job = int(ticket - w1_count);
            int idx = plan.columns_first ? job % plan.tiles : job / L2;
            const int col = plan.columns_first ? job / plan.tiles : job % L2;
            if constexpr (ShortRefill<Height>) {
                // Rotate only W2 tickets. W1 keeps its original claim order.
                const int last_idx = plan.tiles - 1;
                idx = idx == last_idx ? short_tile : (idx >= short_tile ? idx + 1 : idx);
            }
            project(std::false_type{}, idx, col);
            // The ticket barrier protects shared memory on the next iteration.
            // Only a wrap needs an earlier barrier before retiring this slot.
            if (reuse) {
                __syncthreads();
                if (!threadIdx.x)
                    atomicAdd(p.options.retired + 2 * (idx % ring) + 1, 1u);
            }
        }
    }
    isa::wait_stores();
    isa::wait_remote_stores();
    __syncwarp();
    if (threadIdx.x % 32 == 0)
        isa::fence_system_uncached();
}

template <int Height, bool Assist = false, bool OrderExperts = false, bool CompactOnly = true>
__global__ __launch_bounds__(TileGeometry<Height>::Threads) void compute(Launch p, int workers, Refill refill) {
    compute_queue<Height, Assist, OrderExperts, false, CompactOnly>(p, workers, refill);
}

__global__ void pack_input_kernel(Launch p) {
    trace_unit(p, 1);
    auto* local = p.peers[p.rank];
    auto* x = local + p.x_offset;
    auto* sf = reinterpret_cast<float*>(local + p.sf_offset);
    auto* counts = p.route_counts;
    const uint32_t tokens = uint32_t(p.tokens);
    constexpr uint32_t Warps = 8;
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    __shared__ uint32_t claim;
    if (!threadIdx.x)
        claim = atomicAdd(counts, Warps);
    isa::sync_tsm();
    uint32_t completed = 0;
    uint32_t first = claim;
    while (first < tokens) {
        const uint32_t row = first + warp;
        if (row < tokens) {
            const int64_t offset = int64_t(row) * H;
            quantize_row<false, H>(p.input + offset, x + offset, sf + row);
        }
        completed += min(Warps, tokens - first);
        isa::sync_tsm();
        if (!threadIdx.x)
            claim = atomicAdd(counts, Warps);
        isa::sync_tsm();
        first = claim;
    }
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

constexpr int CompactDispatchBlocks = 8 * SP_MOE_DISPATCH_CES;

constexpr auto M80Order = CanOrderExperts ? ExpertOrder::LongFirst : ExpertOrder::Natural;

template <int Rows>
inline hggcError_t configure(const Partition& part, FP8BlockBudget& budget) {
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
        // Only kernel variants using this role share its occupancy limit.
        const int limit = active * units;
        blocks = blocks ? std::min(blocks, limit) : limit;
        return active ? hggcSuccess : hggcErrorInvalidConfiguration;
    };
    budget = {};
    if constexpr (Rows != 80) {
        if (auto err = configure_role(reinterpret_cast<const void*>(dispatch<Rows>), part.dispatch_mask,
                                      part.dispatch_units, dispatch_threads<Rows>, 0, budget.dispatch); err != hggcSuccess)
            return err;
    }
    auto configure_queue = [&](auto order) {
        constexpr bool OrderExperts = decltype(order)::value;
        if constexpr (CompactDecode && PullGroups<Rows> != 0) {
            constexpr auto order_kind = OrderExperts ? ExpertOrder::LongFirst : ExpertOrder::Natural;
            auto pull = reinterpret_cast<const void*>(dispatch<Rows, 512, order_kind>);
            if (auto err = configure_role(pull, part.dispatch_mask, part.dispatch_units, 512, 0, budget.dispatch);
                err != hggcSuccess)
                return err;
            if constexpr (OrderExperts && Rows == 96) {
                auto light = reinterpret_cast<const void*>(dispatch<Rows, 512, ExpertOrder::ShortFirst>);
                if (auto err = configure_role(light, part.dispatch_mask, part.dispatch_units, 512, 0, budget.dispatch);
                    err != hggcSuccess)
                    return err;
            }
        }
        if constexpr (CompactDecode) {
            if constexpr (!CanOrderExperts || OrderExperts || Rows < 64) {
                auto helper = reinterpret_cast<const void*>(compute<Rows, true, OrderExperts, true>);
                if (auto err = configure_role(helper, part.dispatch_mask, part.dispatch_units,
                                              G::Threads, G::Bytes, budget.helper); err != hggcSuccess)
                    return err;
            }
        }
        auto main = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts, true>);
        return configure_role(main, part.compute_mask, part.compute_units, G::Threads, G::Bytes, budget.routed);
    };
    constexpr bool ordered = Rows == 80 && M80Order != ExpertOrder::Natural;
    if (auto err = configure_queue(std::bool_constant<ordered>{}); err != hggcSuccess)
        return err;
    if constexpr (CanOrderExperts && (Rows == 64 || Rows == 96 || Rows == 128 || Rows == 192)) {
        if (auto err = configure_queue(std::true_type{}); err != hggcSuccess)
            return err;
    }
    // Configure the rare non-compact fallback kernel (scale_span > 4) without
    // bloating the hot compact compute / shared_kernel instantiations.
    if constexpr (Rows != 80) {
        using GF = TileGeometry<Rows, false>;
        int fallback_blocks = 0;
        if (auto err = configure_role(reinterpret_cast<const void*>(compute<Rows, false, false, false>),
                                      part.compute_mask, part.compute_units, GF::Threads, GF::Bytes, fallback_blocks);
            err != hggcSuccess)
            return err;
    }
    // All SE variants for this routed shape must fit the shared CTA budget.
    // PairedShared / CachedPairedShared are always 2 CTAs/CU and clamped in launch_roles,
    // so do not let them shrink budget.shared for higher-occupancy SharedPlan<64>.
    auto configure_shared = [&](auto shape, int& target_budget) {
        using Plan = decltype(shape);
        constexpr bool Inline = InlineRefill<Rows, Plan>;
        constexpr int Bytes = Inline ? std::max(Plan::Bytes, G::Bytes) : Plan::Bytes;
        if constexpr (Inline && CanOrderExperts && (Rows == 64 || Rows == 80 || Rows == 96 || Rows == 128 || Rows == 192)) {
            if (auto err = configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, Rows, true>),
                                          part.compute_mask, part.compute_units, Plan::Threads, Bytes, target_budget);
                err != hggcSuccess)
                return err;
        }
        constexpr bool is_paired_plan = std::is_same_v<Plan, PairedShared> || std::is_same_v<Plan, CachedPairedShared>;
        if constexpr (!Inline || !CanOrderExperts || (!is_paired_plan && Rows < 64)) {
            if (auto err = configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, Inline ? Rows : 0, false>),
                                          part.compute_mask, part.compute_units, Plan::Threads, Bytes, target_budget);
                err != hggcSuccess)
                return err;
        }
        // Always ensure non-inline SharedPlan<Rows> is bound for rare non-compact fallback.
        if constexpr (Inline && std::is_same_v<Plan, S>) {
            int fb_se = 0;
            if (auto err = configure_role(reinterpret_cast<const void*>(shared_kernel<Plan, 0, false>),
                                          part.compute_mask, part.compute_units, Plan::Threads, Plan::Bytes, fb_se);
                err != hggcSuccess)
                return err;
        }
        return hggcSuccess;
    };
    if (auto err = configure_shared(S{}, budget.shared); err != hggcSuccess)
        return err;
    if constexpr (Rows == 16 && CompactDecode) {
        if (auto err = configure_shared(ShortShared{}, budget.shared); err != hggcSuccess)
            return err;
        int wide_budget = 0;
        if (auto err = configure_shared(WideShared{}, wide_budget); err != hggcSuccess)
            return err;
        if (wide_budget < 4 * part.compute_units)
            budget.shared = std::min(budget.shared, wide_budget);
        return hggcSuccess;
    }
    if constexpr (CompactDecode && Rows >= 64) {
        int paired_budget = 0;
        if (auto err = configure_shared(PairedShared{}, paired_budget); err != hggcSuccess)
            return err;
        if (auto err = configure_shared(CachedPairedShared{}, paired_budget); err != hggcSuccess)
            return err;
        if (paired_budget < 2 * part.compute_units)
            budget.shared = std::min(budget.shared, paired_budget);
    }
    if constexpr (Rows == 128 && CanOrderExperts)
        return configure_shared(TallShared{}, budget.shared);
    return hggcSuccess;
}

// Calibration happens once per workspace before capture. CE splits have
// distinct JIT modules so changing one cannot retarget another graph.
inline hggcError_t configure_all(FP8GridConfig& grids, int show) {
    Partition part{};
    if (auto err = partition(part); err != hggcSuccess)
        return err;
    grids.dispatch_units = part.dispatch_units;
    grids.compute_units = part.compute_units;
    if constexpr (CompactDecode) {
        if (auto err = bind(reinterpret_cast<const void*>(pack_input_kernel), part.compute_mask); err != hggcSuccess)
            return err;
    }
    if (auto err = configure<16>(part, grids.tiles[GridIndex<16>]); err != hggcSuccess)
        return err;
    if (auto err = configure<32>(part, grids.tiles[GridIndex<32>]); err != hggcSuccess)
        return err;
    if (auto err = configure<48>(part, grids.tiles[GridIndex<48>]); err != hggcSuccess)
        return err;
    if (auto err = configure<64>(part, grids.tiles[GridIndex<64>]); err != hggcSuccess)
        return err;
    if constexpr (CompactDecode) {
        if (auto err = configure<80>(part, grids.tiles[GridIndex<80>]); err != hggcSuccess)
            return err;
    }
    if (auto err = configure<96>(part, grids.tiles[GridIndex<96>]); err != hggcSuccess)
        return err;
    if (auto err = configure<128>(part, grids.tiles[GridIndex<128>]); err != hggcSuccess)
        return err;
    if (auto err = configure<192>(part, grids.tiles[GridIndex<192>]); err != hggcSuccess)
        return err;
    if (show) {
        std::printf("[SP MoE] dispatch=%08x compute+shared=%08x dispatch_units=%d compute_units=%d\n",
                    part.dispatch_mask, part.compute_mask, grids.dispatch_units, grids.compute_units);
        std::fflush(stdout);
    }
    // Finalize runs after all streams join, so leave it unbound to use every CU.
    return hggcSuccess;
}

template <int Rows, ExpertOrder Order = ExpertOrder::Natural, typename S = SharedPlan<Rows>, bool CompactOnly = true>
inline hggcError_t launch_roles(const Launch& p, hggcStream_t stream, hggcStream_t side, hggcEvent_t start,
                                hggcEvent_t done) {
    using G = TileGeometry<Rows, CompactOnly>;
    constexpr bool OrderExperts = Order != ExpertOrder::Natural;
    if (!side || side == stream || !start || !done)
        return hggcErrorInvalidConfiguration;
    const auto& budget = p.options.grids.tiles[GridIndex<Rows>];
    const bool has_se = p.shared_x && p.tokens > 0;
    // Only concurrent users of the compute partition need the common
    // residency bound. A rank with no local SE can use its full routed grid.
    constexpr bool is_paired_se = std::is_same_v<S, PairedShared> || std::is_same_v<S, CachedPairedShared>;
    int grid = has_se ? std::min(budget.routed, budget.shared) : budget.routed;
    if constexpr (is_paired_se)
        grid = std::min(grid, 2 * p.options.grids.compute_units);
    if constexpr (std::is_same_v<S, WideShared>)
        grid = std::min(grid, 4 * p.options.grids.compute_units);
    if constexpr (!CompactOnly) {
        constexpr int fb_occ = G::Bytes > 128 * 1024 ? 1 : 2;
        grid = std::min(grid, fb_occ * p.options.grids.compute_units);
    }
    if constexpr (Rows == 16 && CompactDecode)
        grid = std::min(grid, (CompactExperts >= 32 ? 8 : 6) * p.options.grids.compute_units);
    const bool compact = compact_routes_enabled(p);
    const bool parallel_dispatch = Rows == 80 || (compact && PullGroups<Rows> != 0);
    // For sparse M16 tiles, use a full CE of pulls once the return
    // grid has enough five-warp groups to keep the reduction busy.
    const bool narrow_dispatch = compact && Rows == 16 && H % 1280 == 0 &&
                                 (has_se || p.tokens * TopK <= 2 * CompactExperts) &&
                                 p.tokens * (H / 1280) >= 32;
    const int tiles = (p.tokens + S::M - 1) / S::M;
    constexpr int se_gates = 2 * I / S::N;
    // For PairedShared / CachedPairedShared (M=256, N=128), use 1 team with exact width
    // dividing Gates so N-major loops reuse weights across M tiles with zero SE_QUANT bubble.
    constexpr int max_teams = is_paired_se ? 1 : ((Rows <= 64 || Rows > 80) ? 2 : 1);
    const int teams = has_se ? std::min(tiles, std::min(max_teams, grid - 1)) : 0;
    if (has_se && (!teams || !p.options.shared_stream || p.options.shared_stream == side ||
                   p.options.shared_stream == stream || !p.options.shared_done))
        return hggcErrorInvalidConfiguration;
    // Explicit graph nodes drop the dispatch masks on Sail 2.2. Capture
    // independent stream roots and join them only at finalize.
    if (auto err = hggcEventRecord(start, stream); err != hggcSuccess)
        return err;
    if (auto err = hggcStreamWaitEvent(side, start, 0); err != hggcSuccess)
        return err;
    int width = (Rows == 64 || Rows == 80) ? se_gates : shared_columns<S>;
    if constexpr (is_paired_se) {
        width = (grid - 1 >= se_gates) ? se_gates : (se_gates + 1) / 2;
    } else if constexpr (InlineRefill<Rows, S>) {
        if (compact && teams == 1 && tiles == 1 && width > se_gates)
            width = se_gates;
    }
    const int dense = teams ? teams * std::min(width, (grid - 1) / teams) : 0;
    const int workers = grid - dense;
    const int64_t gate_jobs = int64_t(p.tokens) * TopK * (2 * I / G::N);
    const bool small_gate = has_se && compact && Rows == 16 && gate_jobs <= 2 * workers;
    const bool short_gate = small_gate && gate_jobs <= workers;
    // With few local experts, a second wave can retire before an SE
    // refill has enough work to amortize its launch.
    const bool skip_refill = short_gate || (small_gate && CompactExperts <= 32);
    const auto refill = has_se && !skip_refill ? Refill::Pending : Refill::None;
    if (parallel_dispatch) {
        // With 1 dispatch CE (3 CUs), keep 4 pull CTAs/CU (12 CTAs) active across M>=32
        // so 4KB FP8 row pulls saturate ICN/HBM without starving compute.
        const bool limited = (SP_MOE_DISPATCH_CES > 1) && (Rows <= 80 || (has_se && Order == ExpertOrder::ShortFirst));
        const int pulls = std::min(budget.dispatch, limited ? 2 * p.options.grids.dispatch_units :
                                   std::max(CompactDispatchBlocks, 4 * p.options.grids.dispatch_units));
        dispatch<Rows, 512, Order><<<pulls, 512, 0, stream>>>(p, pulls);
    } else if constexpr (Rows != 80) {
        // Even a single estimated W1 wave can receive several remote tiles.
        // Start one pull CTA per dispatch unit for a short gate.
        const int units = p.options.grids.dispatch_units;
        const int pulls = short_gate ? units :
                          narrow_dispatch ? std::max(4, units) :
                          small_gate && CompactExperts > 32 ? 2 * units : units;
        // Keep all dispatch CTAs within the partition's residency budget.
        const int blocks = std::min(budget.dispatch, compact && Rows == 16 ? 2 * units : pulls);
        dispatch<Rows><<<blocks, dispatch_threads<Rows>, 0, stream>>>(p, std::min(blocks, pulls));
    }
    if (auto err = hggcGetLastError(); err != hggcSuccess)
        return err;
    int helper_blocks = 0;
    if constexpr (CompactDecode) {
        // When one down-projection tile per expert fits in two waves,
        // a full refill grid mostly contends for the last few tickets.
        const bool short_queue = Rows == 16 && CompactExperts * (H / G::N) <= 2 * budget.routed;
        const int resident = short_queue ? std::min(budget.helper, 2 * CompactDispatchBlocks) : budget.helper;
        // Helpers claim only dynamic work, so a short tail can refill
        // dispatch slots as soon as the first helper wave retires.
        const int refill_blocks = parallel_dispatch ? (has_se ? CompactDispatchBlocks : 2 * CompactDispatchBlocks) : 0;
        helper_blocks = std::max(resident, narrow_dispatch ? 20 : refill_blocks);
    }
    auto launch_helper = [&]() -> hggcError_t {
        if constexpr (CompactDecode && CompactOnly && (!CanOrderExperts || OrderExperts || Rows < 64)) {
            compute<Rows, true, OrderExperts, true><<<helper_blocks, G::Threads, G::Bytes, stream>>>(p, workers, refill);
            return hggcGetLastError();
        }
        return hggcSuccess;
    };
    const bool early_helper = CompactDecode && CompactOnly && Rows >= 64 && has_se;
    if (early_helper) {
        if (auto err = launch_helper(); err != hggcSuccess)
            return err;
    }
    // Launch shared_kernel before routed compute so SE starts immediately during dispatch/pack.
    if (has_se) {
        if (auto err = hggcStreamWaitEvent(p.options.shared_stream, start, 0); err != hggcSuccess)
            return err;
        auto launch_shared = [&] {
            if constexpr (CompactOnly && InlineRefill<Rows, S> && (!CanOrderExperts || OrderExperts || Rows < 64)) {
                constexpr int Bytes = std::max(S::Bytes, G::Bytes);
                shared_kernel<S, Rows, OrderExperts><<<dense, S::Threads, Bytes, p.options.shared_stream>>>(
                    p, teams, workers);
                return hggcGetLastError();
            }
            if constexpr (Rows == 16 && CompactDecode && CompactOnly) {
                if (short_gate && p.tokens <= ShortShared::M) {
                    shared_kernel<ShortShared><<<dense, ShortShared::Threads, ShortShared::Bytes, p.options.shared_stream>>>(p, teams);
                    return hggcGetLastError();
                }
            }
            shared_kernel<S><<<dense, S::Threads, S::Bytes, p.options.shared_stream>>>(p, teams);
            if (auto err = hggcGetLastError(); err != hggcSuccess || skip_refill)
                return err;
            compute<Rows, false, OrderExperts, CompactOnly><<<dense, G::Threads, G::Bytes, p.options.shared_stream>>>(
                p, workers, Refill::Active);
            return hggcGetLastError();
        };
        if (auto err = launch_shared(); err != hggcSuccess)
            return err;
        if (auto err = hggcEventRecord(p.options.shared_done, p.options.shared_stream); err != hggcSuccess)
            return err;
    }
    // Pack large BF16 inputs on compute_mask in parallel with route exchange.
    if constexpr (CompactDecode) {
        if (p.input && compact && p.tokens >= 64) {
            const int cu = p.options.grids.compute_units;
            const int max_blocks = (p.tokens + 7) / 8;
            const int pblocks = std::min(max_blocks, has_se ? 3 * cu : 4 * cu);
            pack_input_kernel<<<pblocks, 256, 0, side>>>(p);
            if (auto err = hggcGetLastError(); err != hggcSuccess)
                return err;
        }
    }
    compute<Rows, false, OrderExperts, CompactOnly><<<workers, G::Threads, G::Bytes, side>>>(p, workers, refill);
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
    // Unbound 39-CU finalize: use full-token double-buffered combine with SE prefetch.
    if constexpr (CompactDecode && H % 2048 == 0) {
        if (has_se && p.tokens >= 64) {
            finalize<256, true, true><<<p.tokens, 256, 0, stream>>>(p);
            return hggcGetLastError();
        }
        if (p.tokens >= 64) {
            finalize<256, true, false><<<p.tokens, 256, 0, stream>>>(p);
            return hggcGetLastError();
        }
        const int groups = p.tokens * (H / 2048);
        if (groups >= 39) {
            finalize<256><<<groups, 256, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 1280 == 0) {
        if (has_se && p.tokens > 128) {
            finalize<160, true, true><<<p.tokens, 160, 0, stream>>>(p);
            return hggcGetLastError();
        }
        if constexpr (H % 2560 == 0) {
            if (has_se && p.tokens >= 128) {
                finalize<320, true, true><<<p.tokens, 320, 0, stream>>>(p);
                return hggcGetLastError();
            }
        }
        if (p.tokens >= 128) {
            finalize<160, true, false><<<p.tokens, 160, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    if constexpr (CompactDecode && H % 1024 == 0) {
        if (has_se && p.tokens > 128) {
            finalize<128, true, true><<<p.tokens, 128, 0, stream>>>(p);
            return hggcGetLastError();
        }
        if (p.tokens > 128) {
            finalize<128, true, false><<<p.tokens, 128, 0, stream>>>(p);
            return hggcGetLastError();
        }
    }
    // A complete return grid lets ten warps share a single owner check.
    if constexpr (CanOrderExperts && H % 2560 == 0) {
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
    const int rows = routed_rows(p);
    if (!p.options.w1_compact || !p.options.w2_compact) {
        switch (rows) {
            case 16:  return launch_roles<16, ExpertOrder::Natural, SharedPlan<16>, false>(p, stream, side, start, done);
            case 32:  return launch_roles<32, ExpertOrder::Natural, SharedPlan<32>, false>(p, stream, side, start, done);
            case 48:  return launch_roles<48, ExpertOrder::Natural, SharedPlan<48>, false>(p, stream, side, start, done);
            case 64:
            case 80:  return launch_roles<64, ExpertOrder::Natural, SharedPlan<64>, false>(p, stream, side, start, done);
            case 96:  return launch_roles<96, ExpertOrder::Natural, SharedPlan<96>, false>(p, stream, side, start, done);
            case 128: return launch_roles<128, ExpertOrder::Natural, SharedPlan<128>, false>(p, stream, side, start, done);
            default:  return launch_roles<192, ExpertOrder::Natural, SharedPlan<192>, false>(p, stream, side, start, done);
        }
    }
    const bool use_paired_se = p.shared_x && compact_routes_enabled(p) && p.tokens > TallShared::M;
    const bool use_cached_se = use_paired_se && p.tokens > PairedShared::M;
    switch (rows) {
        case 16:
            // A single wider SE tile reads each weight stripe once and
            // leaves the second team's CTAs available for routed work.
            if (p.shared_x && compact_routes_enabled(p) &&
                p.tokens > SharedPlan<16>::M && p.tokens <= WideShared::M)
                return launch_roles<16, ExpertOrder::Natural, WideShared>(p, stream, side, start, done);
            return launch_roles<16>(p, stream, side, start, done);
        case 32: return launch_roles<32>(p, stream, side, start, done);
        case 48: return launch_roles<48>(p, stream, side, start, done);
        case 64:
            if constexpr (CanOrderExperts) {
                if (p.tokens > 0 && compact_routes_enabled(p)) {
                    if (use_cached_se)
                        return launch_roles<64, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                    if (use_paired_se)
                        return launch_roles<64, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                    return launch_roles<64, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
            }
            if constexpr (CompactDecode) {
                if (use_cached_se)
                    return launch_roles<64, ExpertOrder::Natural, CachedPairedShared>(p, stream, side, start, done);
                if (use_paired_se)
                    return launch_roles<64, ExpertOrder::Natural, PairedShared>(p, stream, side, start, done);
            }
            return launch_roles<64>(p, stream, side, start, done);
        case 80:
            if constexpr (CompactDecode) {
                if (use_cached_se)
                    return launch_roles<80, M80Order, CachedPairedShared>(p, stream, side, start, done);
                if (use_paired_se)
                    return launch_roles<80, M80Order, PairedShared>(p, stream, side, start, done);
                return launch_roles<80, M80Order>(p, stream, side, start, done);
            }
            return hggcErrorInvalidConfiguration;
        case 96:
            if constexpr (CanOrderExperts) {
                if (p.tokens > 0 && compact_routes_enabled(p)) {
                    if (p.tokens <= SharedPlan<96>::M)
                        return launch_roles<96, ExpertOrder::ShortFirst>(p, stream, side, start, done);
                    if (use_cached_se)
                        return launch_roles<96, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                    if (use_paired_se)
                        return launch_roles<96, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                    return launch_roles<96, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
            }
            if constexpr (CompactDecode) {
                if (use_cached_se)
                    return launch_roles<96, ExpertOrder::Natural, CachedPairedShared>(p, stream, side, start, done);
                if (use_paired_se)
                    return launch_roles<96, ExpertOrder::Natural, PairedShared>(p, stream, side, start, done);
            }
            return launch_roles<96>(p, stream, side, start, done);
        case 128:
            if constexpr (CanOrderExperts) {
                if (p.shared_x && compact_routes_enabled(p)) {
                    if (use_cached_se)
                        return launch_roles<128, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                    if (use_paired_se)
                        return launch_roles<128, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                    if (p.tokens > SharedPlan<128>::M && p.tokens <= TallShared::M)
                        return launch_roles<128, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
                }
                if (p.tokens > 0 && compact_routes_enabled(p))
                    return launch_roles<128, ExpertOrder::LongFirst>(p, stream, side, start, done);
            }
            if constexpr (CompactDecode) {
                if (use_cached_se)
                    return launch_roles<128, ExpertOrder::Natural, CachedPairedShared>(p, stream, side, start, done);
                if (use_paired_se)
                    return launch_roles<128, ExpertOrder::Natural, PairedShared>(p, stream, side, start, done);
            }
            return launch_roles<128>(p, stream, side, start, done);
        default:
            if constexpr (CanOrderExperts) {
                if (p.tokens > 0 && compact_routes_enabled(p)) {
                    if (use_cached_se)
                        return launch_roles<192, ExpertOrder::LongFirst, CachedPairedShared>(p, stream, side, start, done);
                    if (use_paired_se)
                        return launch_roles<192, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                    return launch_roles<192, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
            }
            if constexpr (CompactDecode) {
                if (use_cached_se)
                    return launch_roles<192, ExpertOrder::Natural, CachedPairedShared>(p, stream, side, start, done);
                if (use_paired_se)
                    return launch_roles<192, ExpertOrder::Natural, PairedShared>(p, stream, side, start, done);
            }
            return launch_roles<192>(p, stream, side, start, done);
    }
}

}  // namespace sp_moe

extern "C" int sp_moe_configure_partition(sp_moe::FP8GridConfig* grids, int show_log) {
    return int(sp_moe::configure_all(*grids, show_log));
}

extern "C" int fp8_fp4_sp_moe(const sp_moe::Launch* request, hggcStream_t stream,
                             hggcStream_t side, hggcEvent_t start, hggcEvent_t done) {
    return sp_moe::launch(*request, stream, side, start, done);
}
