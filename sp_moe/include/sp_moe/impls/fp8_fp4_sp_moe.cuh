#pragma once

#include <sp_moe/scheduler/fp8_fp4_sp_moe.cuh>
#include <sp_moe/epilogue/fp8_fp4_sp_moe.cuh>
#include <sp_moe/common/block_mma.cuh>

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace sp_moe {

template <bool First, int Rows, typename Project, int Cycles>
__device__ __forceinline__ void run_shared_tile(const Launch& p, int tile, int column, int teams,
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
        // Reuse the SE weights in L2 across independent M tiles.
        auto multiply = [&](auto streaming) {
            return P::template run<decltype(streaming)::value, Cycles, !First>(
                a, b, rows, reinterpret_cast<typename P::Stage*>(memory), ready, expected);
        };
        const auto acc = teams > 1 ? multiply(std::false_type{}) : multiply(std::true_type{});
        shared_epilogue<First, P>(p, acc, rows, base, task);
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
        __syncthreads();
        const uint32_t first = claim;
        if (first >= tokens)
            break;
        const uint32_t row = first + threadIdx.x / 32;
        if (row < tokens) {
            const int64_t offset = int64_t(row) * H;
            quantize_row<false, H>(p.input + offset, x + offset, sf + row);
        }
        completed += min(warps, tokens - first);
        __syncthreads();
    }
    if (completed) {
        isa::wait_stores();
        __syncwarp();
        if (threadIdx.x % 32 == 0)
            isa::fence_system_uncached();
        __syncthreads();
        if (!threadIdx.x)
            isa::fetch_add_device(counts + 1, completed);
    }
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

    template <int Threads>
    __device__ static __forceinline__ RoutePacket exchange(const Launch& p, uint32_t epoch, int src,
                                                           uint32_t* sent) {
        constexpr int Peers = CompactRanks, Local = CompactExperts;
        static_assert(Local <= (1 << ExpertBits) && Threads % Peers == 0 && Threads / Peers >= Inline);
        __shared__ uint32_t heads[Peers][Inline], inbox[Peers];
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
                    isa::store_bypass(route_bank(p, dst, p.rank, epoch) + off, (uint32_t(e) % Local << ReturnPeerShift) | j);
                }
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
            prepare_input(p);
            if (!t) {
                const uint32_t expected = uint32_t(p.tokens);
                while (isa::acquire_device(p.route_counts + 1) != expected)
                    isa::pause();
            }
            __syncthreads();
        }
        // Every source publishes once, even when empty. The previous word
        // in this bank is two epochs old (four on wrap), so its tag differs.
        if (t < Peers) {
            const uint32_t tag = epoch & TagMask;
            comm::publish_epoch(header(p, t).arrivals[epoch & 1u] + p.rank, (word << TagBits) | tag);
            const auto* flag = header(p, p.rank).arrivals[epoch & 1u] + t;
            while (((word = isa::acquire(flag)) & TagMask) != tag)
                isa::pause();
            inbox[t] = word >> TagBits;
        }
        __syncthreads();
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
            quantize_row<false, H>(p.input + offset, src + p.x_offset + offset,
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
    const int t = threadIdx.x;
    // Initialize the exchange counters at the same barrier as the election.
    __shared__ uint32_t owner_epoch, sent[Peers];
    __shared__ uint32_t count[Local], cursor[Local], base[Local], starts[Local];
    if (t < Peers)
        sent[t] = 0;
    if (t < Local)
        count[t] = 0;
    if (t == 0) {
        // All CTAs participate once, even those that skip the pull. The
        // first resident CTA wins and the last arrival resets the counter
        // for the next launch, whose grid size may differ.
        const bool owner = atomicInc(&q.arrived, gridDim.x - 1) == 0;
        const uint32_t epoch = next_epoch(p);
        if (owner) {
            q.start = epoch;
            q.w1_ticket = q.ready = q.pull = q.w2_ticket = 0;
        } else if (!p.input) {
            wait_for(&q.metadata, epoch);
        }
        owner_epoch = owner ? epoch : 0;
    }
    __syncthreads();
    const uint32_t epoch = owner_epoch;
    if (!epoch) {
        if (p.input) {
            prepare_input(p);
            if (!t)
                wait_for(&q.metadata, next_epoch(p));
            __syncthreads();
        }
        return;
    }
    constexpr int Team = DispatchThreads / Peers;
    const int src = t / Team;
    const auto* in = route_bank(p, p.rank, src, epoch);
    const auto packet = RoutePacket::exchange<DispatchThreads>(p, epoch, src, sent);
    const int n = packet.size();
    // Keep the common routes and their histogram offsets in registers.
    // Count uncached routes first so they own the first rows of each
    // expert. Cached routes reserve positions after that prefix.
    constexpr int Cached = 4;
    const int lane_in_team = t % Team;
    const int overflow = lane_in_team + Cached * Team;
    uint32_t entries[Cached]{};
    int positions[Cached]{};
    #pragma unroll
    for (int j = 0; j < Cached; ++j) {
        const int idx = lane_in_team + j * Team;
        if (idx < n)
            entries[j] = packet.entry(in, idx);
    }
    for (int j = overflow; j < n; j += Team)
        atomicAdd(count + (isa::load_bypass(in + j) >> ReturnPeerShift), 1u);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < Cached; ++j)
        if (lane_in_team + j * Team < n)
            positions[j] = atomicAdd(count + (entries[j] >> ReturnPeerShift), 1u);
    __syncthreads();
    // One warp can scan up to 32 owners. Only the two-warp case needs
    // a CTA barrier to join the prefixes before writing tile metadata.
    constexpr int Waves = (Local + 31) / 32;
    __shared__ uint32_t wave_sums[Waves][5];
    if (t < Waves * 32) {
        const uint32_t rows = t < Local ? count[t] : 0;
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
        if constexpr (Order != ExpertOrder::Natural) {
            static_assert(Order == ExpertOrder::Natural || Local <= 32);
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
        const uint32_t tiles = base[t] + (t < 32 ? 0 : wave_sums[0][1]);
        starts[t] = cursor[t] + (t < 32 ? 0 : wave_sums[0][0]) - rows;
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
    #pragma unroll
    for (int j = 0; j < Cached; ++j)
        if (lane_in_team + j * Team < n)
            scatter(entries[j], positions[j]);
    for (int j = overflow; j < n; j += Team) {
        const uint32_t entry = isa::load_bypass(in + j);
        scatter(entry, atomicAdd(cursor + (entry >> ReturnPeerShift), 1u));
    }
    isa::wait_stores();
    __syncthreads();
    if (t == 0)
        isa::release_device(&q.metadata, epoch);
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
    if (lane == 0) {
        isa::store_bypass(p.grouped_sf + dest, scale);
        if (!compact)
            isa::store_bypass(p.return_rows + block * Rows + r, encode_return_row(src, j));
    }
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
        isa::release_device(p.tile_ready + slot, credit);
    else
        arrive(p.tile_ready + slot, credit);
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
    for (int start = blockIdx.x;; start += blocks) {
        int ticket = start;
        if constexpr (Groups > 1) {
            if (!threadIdx.x)
                job = int(atomicAdd(&q.pull, 1u));
            __syncthreads();
            ticket = job;
        }
        const int tile = ticket / Groups;
        if (tile >= tiles)
            return;
        const int rows = isa::load_bypass(&p.tiles[tile].rows);
        const int first = ticket % Groups * Warps + int(threadIdx.x) / 32;
        for (int row = first; row < rows; row += Warps * Groups) {
            const uint32_t desc = isa::load_bypass(p.return_rows + tile * Rows + row);
            pull_row<Rows>(p, tile, row, tile, desc >> ReturnPeerShift, desc & ReturnSlotMask, true);
        }
        isa::wait_stores();
        __syncthreads();
        if (!threadIdx.x)
            publish_pull<Groups == 1>(p, q, tile, Rows / Groups, first < rows);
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
__global__ __launch_bounds__(DispatchThreads, 1) void dispatch(Launch p, int blocks) {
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
        constexpr int SparseRows = CompactExperts > 32 ? Warps / 2 : Height;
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

// One N16 x K64 MXFP4 tile is the left operand. The right operand
// selects 16 columns, arranged so each lane gets four consecutive K
// values per output row. E2M1 one has code 2 and E8M0 one has code 127.
struct MxFp4Decoder {
    uint4 selectors;

    __device__ __forceinline__ explicit MxFp4Decoder(int lane) {
        const int column = lane / 4;
        const int offset = (column & 1) + (column / 2) * 4 - (lane % 4) * 8;
        auto select = [=](int k) {
            const unsigned pos = unsigned(offset + k);
            return pos < 8 ? 2u << (4 * (pos & 7)) : 0u;
        };
        selectors = {select(0), select(2), select(16), select(18)};
    }

    __device__ __forceinline__ uint4 matrix(int k32, int half) const {
        const uint32_t lo = half ? selectors.z : selectors.x;
        const uint32_t hi = half ? selectors.w : selectors.y;
        return k32 ? uint4{0, lo, 0, hi} : uint4{lo, 0, hi, 0};
    }

    __device__ __forceinline__ static uint4 pack(const Accumulator& a, const Accumulator& b) {
        // With E8M0 in [114, 140], every nonzero decoded weight is a
        // normal E5M2 value. The FP32 to E5M2 conversion is lossless.
        auto word = [](const float* row) {
            return isa::e5m2_quad(row[0], row[1], row[4], row[5]);
        };
        return {word(a.v), word(b.v), word(a.v + 2), word(b.v + 2)};
    }
};

enum class KTail { Separate, Fold, Drain };

template <int M, int N, int KBytes, int ChunkBytes, int StageCount, int RowPanels, int AStride>
struct FP8FP4Project : BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels> {
    using Shape = BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels>;
    using Result = typename Shape::Result;
    using Atom = MmaAtom<false, true>;

    static_assert(Shape::Chunk == 64 || Shape::Chunk == 128);
    static constexpr int WeightSlices = Shape::Chunk / 64;
    // With three K64 stages, two K128 activation slots cover both the
    // lookahead and the second use. Keep weight loads at K64 granularity.
    static constexpr bool PairedA = M <= 64 && Shape::Chunk == 64 && Shape::Stages == 3 && KBytes % 128 == 0;
    static constexpr int AChunk = PairedA ? 128 : Shape::Chunk;
    using Packets = uint4[Shape::NWarps * WeightSlices * MXWeightWords<false>];
    struct alignas(128) WeightsOnly {
        Packets packets;
    };
    struct alignas(128) TileStorage {
        uint8_t a[M * Shape::Chunk];
        Packets packets;
    };
    using Stage = std::conditional_t<PairedA, WeightsOnly, TileStorage>;
    static constexpr int ScratchBytes = sizeof(Stage) * Shape::Stages + (PairedA ? 2 * M * AChunk : 0);

    // Read the K64 weight codes and scales once. Each K32 half has its
    // own MX decode, E5M2 conversion and MMA. W2 reads the FP8 input
    // at the double-byte pitch of the original BF16 rows.
    template <bool Compact>
    __device__ __forceinline__ static void multiply(
            Result& result, const uint8_t* tile_a, const uint4* pair_base, int warp_m, int warp_n, int lane,
            uint32_t origin) {
        using Activation = copy::ActivationCopy<M, AChunk, AStride, M, false, KBytes / AChunk>;
        // On N128, use the four-panel decode for the full M32 projection.
        // Five M panels keep 160 FP32 accumulators live. Decode and
        // consume a single N16 weight panel before moving to the next.
        constexpr bool down = AStride != KBytes;
        constexpr bool paired = (N == 128 && RowPanels != 2) || (Shape::MWarps == 1 ? RowPanels > 2 : down);
        constexpr int Batch = RowPanels == 5 ? 1 : paired ? 2 : (RowPanels <= 3 ? Shape::NPanels : 1);
        constexpr int Words = MXWeightWords<Compact>;
        const MxFp4Decoder decoder(lane);
        #pragma unroll
        for (int block = 0; block < WeightSlices; ++block) {
            const uint4* packet = pair_base + block * 2 * Words;
            const int stripe = warp_n % 2;
            const auto* scales = reinterpret_cast<const uint32_t*>(packet + 2 * Shape::BWords);
            // Each N64 stripe uses eight uint32 words of compact deltas or
            // 32 words of full exponents. Adding a delta cannot carry across bytes.
            const uint32_t scale = Compact
                ? origin + ((scales[stripe * 8 + lane % 8] >> (2 * (lane / 8))) & 0x03030303u)
                : scales[stripe * 32 + lane];
            uint4 codes[Shape::NPanels];
            #pragma unroll
            for (int n = 0; n < Shape::NPanels; ++n)
                codes[n] = packet[stripe * Shape::BWords + n * 32 + lane];

            if constexpr (RowPanels == 1 && Shape::Chunk == 128 && N == 128) {
                // Pipeline the eight N16 fragments of this K64 packet. Decode the
                // next fragment while converting the previous one, then issue
                // its FP8 MMA. Each accumulator still visits K32 halves in order.
                const uint4 av[] = {Activation::load(tile_a, warp_m * 16, block * 2),
                                    Activation::load(tile_a, warp_m * 16, block * 2 + 1)};
                constexpr int Count = 2 * Shape::NPanels;
                constexpr int Delay = 3;
                Accumulator decoded[Count][2]{};
                uint4 weights[Count];
                #pragma unroll
                for (int step = 0; step < Count + Delay; ++step) {
                    if (step < Count) {
                        const int n = step % Shape::NPanels;
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                            isa::mma<true>(decoded[step][h].v, codes[n], decoder.matrix(step / Shape::NPanels, h),
                                           scale, 0x7f7f7f7fu, n, 0);
                    }
                    isa::schedule_boundary();
                    if (step > 0 && step <= Count)
                        weights[step - 1] = decoder.pack(decoded[step - 1][0], decoded[step - 1][1]);
                    if (step >= Delay) {
                        const int t = step - Delay;
                        Atom::fma(result.block[0][t % Shape::NPanels], av[t / Shape::NPanels], weights[t], 0, 0, 0, 0);
                    }
                    isa::schedule_boundary();
                }
                continue;
            }

            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint4 av[RowPanels];
                #pragma unroll
                for (int m = 0; m < RowPanels; ++m)
                    av[m] = Activation::load(tile_a, (warp_m * RowPanels + m) * 16, block * 2 + k);
                auto consume = [&](int n, const uint4& weight) {
                    #pragma unroll
                    for (int row = 0; row < RowPanels; ++row)
                        Atom::fma(result.block[row][n], av[row], weight, 0, 0, 0, 0);
                };
                if constexpr (RowPanels == 5)
                    isa::schedule_boundary();
                uint4 pending{};
                #pragma unroll
                for (int base = 0; base < Shape::NPanels; base += Batch) {
                    Accumulator decoded[Batch][2]{};
                    uint4 bv[Batch];
                    auto decode = [&](int j, int half) {
                        isa::mma<true>(decoded[j][half].v, codes[base + j], decoder.matrix(k, half),
                                       scale, 0x7f7f7f7fu, base + j, 0);
                    };
                    auto pack = [&](int j) {
                        bv[j] = decoder.pack(decoded[j][0], decoded[j][1]);
                    };
                    auto accumulate = [&](int j) { consume(base + j, bv[j]); };
                    if constexpr (RowPanels == 5) {
                        decode(0, 0);
                        isa::schedule_boundary();
                        decode(0, 1);
                        isa::schedule_boundary();
                        pack(0);
                        accumulate(0);
                        isa::schedule_boundary();
                    } else if constexpr (Batch == 2) {
                        decode(0, 0);
                        decode(1, 0);
                        decode(0, 1);
                        decode(1, 1);
                        isa::schedule_boundary();
                        pack(0);
                        pack(1);
                        isa::schedule_boundary();
                        // For a three-panel N128 projection, consume the trailing
                        // operand after the next pair is packed, still within K32.
                        constexpr bool defer = N == 128 && RowPanels == 3 && Shape::Chunk == 128;
                        if constexpr (defer) {
                            if (base > 0)
                                consume(base - 1, pending);
                            isa::schedule_boundary();
                        }
                        accumulate(0);
                        if (defer && base + Batch < Shape::NPanels)
                            pending = bv[1];
                        else
                            accumulate(1);
                    } else if constexpr (Batch == 4) {
                        // Within one K32, overlap the next N16 MX decode with
                        // E5M2 conversion of the first two independent panels.
                        decode(0, 0);
                        decode(1, 0);
                        decode(0, 1);
                        decode(1, 1);
                        isa::schedule_boundary();
                        decode(2, 0);
                        decode(2, 1);
                        pack(0);
                        pack(1);
                        isa::schedule_boundary();
                        decode(3, 0);
                        decode(3, 1);
                        isa::schedule_boundary();
                        pack(2);
                        pack(3);
                        isa::schedule_boundary();
                        #pragma unroll
                        for (int j = 0; j < Batch; ++j)
                            accumulate(j);
                    } else {
                        static_assert(Batch == 1);
                        // Keep one converted panel in flight. Issue the next
                        // MX decode before consuming the previous FP8 operand.
                        decode(0, 0);
                        decode(0, 1);
                        isa::schedule_boundary();
                        if (base > 0)
                            consume(base - 1, pending);
                        isa::schedule_boundary();
                        pack(0);
                        pending = bv[0];
                    }
                }
                if constexpr (Batch == 1 && RowPanels != 5)
                    consume(Shape::NPanels - 1, pending);
            }
        }
    }

    template <int CycleCount, bool Compact, KTail Tail, bool LatePrefetch, class Prefetch>
    __device__ __forceinline__ static Result run(const uint8_t* a, const uint4* b, int rows, Stage* stages,
                                                const uint32_t* ready, uint32_t epoch, uint32_t origin,
                                                Prefetch prefetch) {
        constexpr int weight_words = MXWeightWords<Compact>;
        using Activation = copy::ActivationCopy<M, Shape::Chunk, AStride, M, false, Shape::KGroups>;
        auto slot_for = [&](int k) -> Stage& { return stages[k % Shape::Stages]; };
        const int warp = int(isa::first_lane(threadIdx.x / 32));
        const int warp_m = warp % Shape::MWarps;
        const int warp_n = warp / Shape::MWarps;
        const int lane = threadIdx.x % 32;

        a = uniform_address(a);
        b = uniform_address(b);
        rows = isa::first_lane(rows);
        auto activation = [&](Stage& stage, int k) -> uint8_t* {
            if constexpr (PairedA)
                return reinterpret_cast<uint8_t*>(stages + Shape::Stages) + ((k / 2) % 2) * M * AChunk + (k % 2) * Shape::Chunk;
            else
                return stage.a;
        };
        auto issue = [&](int k, Stage& stage) {
            if (warp > 0 && warp <= Shape::NWarps / 2) {
                constexpr int words = 2 * WeightSlices * weight_words;
                // One compact K64 packet is 4160 bytes. A K128 transfer combines
                // two packets into 65 rows of 128 bytes.
                constexpr int width = Compact ? Shape::Chunk : copy_width<words>;
                copy::WeightCopy<words, Shape::KGroups, width, true>::issue(stage.packets, b, warp - 1, k);
            }
            if (warp == 0) {
                if (k == 0)
                    wait_tile(ready, epoch);
                if constexpr (PairedA) {
                    // Commit on every step, including odd steps with no A
                    // copy, so wait_group counts the same K64 steps for A and B.
                    if ((k & 1) == 0)
                        isa::copy_swizzled_rows<M, AChunk>(activation(stage, k), a, rows, AStride, k * Shape::Chunk);
                } else {
                    Activation::issue(stage, a, nullptr, rows, k);
                }
            }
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
            const auto* tile_a = activation(stage, k);
            const auto* pair_base = stage.packets + (warp_n / 2) * 2 * WeightSlices * weight_words;
            multiply<Compact>(result, tile_a, pair_base, warp_m, warp_n, lane, origin);
        };
        constexpr int Step = Shape::Stages * CycleCount;
        constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
        // With one group ahead, wait_group<0> can drain a full final iteration.
        // Deeper pipelines can reuse the issue loop up to the last load.
        constexpr bool FoldTail = Tail == KTail::Fold && Ahead == 1 && Shape::KGroups % Step == 0;
        constexpr int LoopEnd = FoldTail ? Shape::KGroups : (Tail == KTail::Drain ? Shape::KGroups - Ahead : Steady);
        for (int base = 0; base < LoopEnd; base += Step) {
            #pragma unroll
            for (int slot = 0; slot < Step; ++slot) {
                if constexpr (Tail == KTail::Drain && LoopEnd > Steady)
                    if (slot == LoopEnd - Steady && base == Steady)
                        break;
                isa::wait_group<Ahead - 1>();
                __syncthreads();
                const int k = base + slot;
                if (!FoldTail || k + Ahead < Shape::KGroups)
                    issue(k + Ahead, slot_for(slot + Ahead));
                // Keep the prefetch at the original tail boundary. Test only
                // slot zero in the longer, partially unrolled iteration.
                if constexpr (!LatePrefetch && LoopEnd > Steady)
                    if (Tail == KTail::Drain ? slot == 0 && base == Steady : k == Steady)
                        prefetch();
                compute(k);
                // K64 already has scheduling boundaries inside the MX decode.
                if constexpr (Shape::Chunk == 128)
                    isa::schedule_boundary();
            }
        }
        #pragma unroll
        for (int k = LoopEnd; k < Shape::KGroups; ++k) {
            if (k + Ahead <= Shape::KGroups)
                isa::wait_group<Ahead - 1>();
            else
                isa::wait_all();
            __syncthreads();
            if (k + Ahead < Shape::KGroups)
                issue(k + Ahead, slot_for(k + Ahead));
            // The operand loaders have acquired the input and joined this
            // CTA barrier even if the main loop did not run. Prefetch the
            // epilogue inputs while the last MMA stages are still in flight.
            if (!LatePrefetch && k == Steady)
                prefetch();
            compute(k);
        }
        // On the M80 grid keep scales and return descriptors out of the
        // accumulator loop, including when a shorter projection is selected.
        if constexpr (LatePrefetch)
            prefetch();
        return result;
    }
};

}  // namespace mma

// Routed and shared compute
template <int Rows>
struct TileGeometry {
    static constexpr int N = tile_n<Rows>;
    // A full M80 tile uses two K128 stages. Its M64 projection keeps
    // three K64 stages and the same four warps.
    template <int M>
    static constexpr int Chunk = (Rows == 16 || M == 80 || Rows == 96 || Rows == 192) ? 128 : 64;
    // Split M192 across four warp groups, each retaining three M16
    // accumulators per N panel. A short tile uses two per group.
    static constexpr int Panels = Rows <= 80 ? Rows / 16 : Rows == 192 ? 3 : Rows / 32;
    // Shorten the live projection without changing the dispatch pitch,
    // ready credits or number of cooperating warps.
    static constexpr int ShortRows = Rows <= 16 ? Rows : Rows == 192 ? 128 : Rows - 16 * (Rows > 80 ? 2 : 1);
    // The W2 input reuses the BF16 W1 row and its double-byte pitch.
    template <int M, bool First>
    using Project = mma::FP8FP4Project<M, N, First ? H : I, Chunk<M>, Chunk<M> == 128 ? 2 : 3,
                                       Panels * M / Rows, First ? H : 2 * I>;
    using Gate = Project<slot_rows<Rows>, true>;
    using Down = Project<slot_rows<Rows>, false>;
    static constexpr int Threads = Gate::Threads;
    static constexpr int Bytes = std::max(Gate::ScratchBytes, Down::ScratchBytes);
};

template <int Height, int Width, int Panels, int Stages, int Unroll>
struct SharedGeometry {
    static constexpr int M = Height;
    static constexpr int N = Width;
    static constexpr int Cycles = Unroll;
    // N128 tiles with four M panels per warp stream a pair of N64 weight panels.
    static constexpr int PacketWidth = N == 128 && Panels == 4 ? 64 : 0;
    using SharedGate = mma::DenseProject<M, N, H, Stages, Panels, PacketWidth>;
    using SharedDown = mma::DenseProject<M, N, I, Stages, Panels, PacketWidth>;
    static constexpr int Threads = SharedGate::Threads;
    static constexpr int Bytes = std::max(SharedGate::ScratchBytes, SharedDown::ScratchBytes);
};

// Keep SE double-buffered on the M16 routed grid. For M32 through
// M80, one four-panel tile covers up to 128 tokens, and run_shared_tile
// drops the unused panels when at most 64 rows are live.
template <int Rows>
using SharedPlan = std::conditional_t<Rows == 16, SharedGeometry<32, 128, 2, 2, 1>,
                   std::conditional_t<Rows <= 80, SharedGeometry<128, 128, 4, 3, 1>,
                                                  SharedGeometry<128, 256, 4, 3, 2>>>;

// M16 can reuse its short SE grid for deep receive queues. On M80,
// each SE CTA can claim routed work after completing its own W2 jobs.
using ShortShared = SharedGeometry<16, 128, 1, 2, 1>;
template <int Rows>
constexpr bool ShortRefill = Rows == 16 && slot_rows<Rows> > 2 * Rows;
template <int Rows>
constexpr bool InlineRefill = Rows == 80 || ShortRefill<Rows>;
template <int Rows>
using RefillPlan = std::conditional_t<Rows == 16, ShortShared, SharedPlan<Rows>>;

using WideShared = SharedGeometry<64, 128, 4, 2, 1>;
using TallShared = SharedGeometry<192, 128, 4, 3, 1>;

template <int Height, bool First, int ProjectRows = slot_rows<Height>>
__device__ __forceinline__ void project_tile(const Launch& p, int idx, int col, const Tile& tile, uint8_t* memory) {
    constexpr int Rows = slot_rows<Height>;
    using G = TileGeometry<Height>;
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
    constexpr bool Staged = !First && (G::N >= 256 || ProjectRows > 32) &&
                            P::ScratchBytes >= ProjectRows * G::N * sizeof(bf16);
    constexpr bool Early = !First && CacheReturnPeers && (Staged || (G::N == 128 && ProjectRows <= 32));
    uint32_t descriptor = 0;
    uint64_t peer = 0;
    auto prefetch = [&]() {
        const int warp_m = (threadIdx.x / 32) % P::MWarps;
        scales.load((First ? p.grouped_sf : p.mid_sf) + base, First ? p.options.w1_inv_scale : p.options.w2_inv_scale,
                    tile.rows, warp_m * P::MPanels * TileM, threadIdx.x % 32);
        if constexpr (Staged || Early) {
            // Once W2 input is ready, fetch one descriptor per lane. Staged
            // stores stripe rows across warps. For staged N128 each half warp
            // writes one row, so consecutive lanes carry paired descriptors.
            const int lane = threadIdx.x % 32;
            constexpr int Stripe = G::N == 128 ? 2 : 1;
            const int row = Staged
                ? (int(threadIdx.x / 32) + (lane / Stripe) * (P::Threads / 32)) * Stripe + lane % Stripe
                : lane;
            descriptor = isa::load_bypass(p.return_rows + idx * Rows + min(row, tile.rows - 1));
            if constexpr (Early)
                peer = reinterpret_cast<uint64_t>(p.peers[lane < p.ranks ? lane : 0] + p.return_offset);
        }
    };
    auto project = [&](auto narrow) {
        constexpr bool Narrow = decltype(narrow)::value;
        constexpr int N = Columns * G::N;
        constexpr int Words = mma::MXWeightWords<Narrow>;
        constexpr int64_t ColumnWords = int64_t(P::NWarps) * (K / 64) * Words;
        constexpr int64_t ExpertWords = Narrow ? compact_expert_bytes(N, K) / sizeof(uint4)
                                               : Columns * ColumnWords;
        const auto* expert = weights + tile.expert * ExpertWords;
        uint32_t origin = 0;
        if constexpr (Narrow) {
            const auto* origins = reinterpret_cast<const uint32_t*>(expert + Columns * ColumnWords);
            const int warp_n = threadIdx.x / 32 / P::MWarps;
            origin = isa::load_bypass(origins + (col * P::NWarps + warp_n) / 2);
        }
        // Drain the two outstanding K64 groups separately on the M64
        // grid and on its four-panel counterpart in an M80 slot.
        using mma::KTail;
        constexpr bool fold = ProjectRows == 80 || Height == 192 ||
                              (Height == 16 && (ProjectRows == 32 || (!First && ProjectRows == 48)));
        constexpr bool drain = Height == 64 || (Height == 80 && ProjectRows == 64);
        constexpr auto tail = drain ? KTail::Drain : (fold ? KTail::Fold : KTail::Separate);
        // Unroll the M80 K loop separately for W1 and W2. Twelve K64
        // steps cover all three weight and both paired activation slots.
        constexpr int unroll = ProjectRows == 80 ? (First ? 4 : 3) :
                               Height >= 32 && Height <= 80 && P::Chunk == 64 ? 4 : 1;
        // Unroll full three-panel tiles in both passes. W1 keeps its
        // separate tail. W2 folds the drain only for complete cycles.
        constexpr int cycles = ShortRefill<Height> && ProjectRows == Rows &&
                               (First || K % (3 * P::Stages * P::Chunk) == 0)
                                   ? 3 : unroll;
        return P::template run<cycles, Narrow, tail, Height == 80>(
            a, expert + col * ColumnWords, tile.rows, reinterpret_cast<typename P::Stage*>(memory),
            ready, uint32_t(gen + 1) * (First ? Rows : 1), origin, prefetch);
    };
    auto acc = compact ? project(std::true_type{}) : project(std::false_type{});
    if constexpr (First) {
        if (gen) {
            if (!threadIdx.x)
                wait_for(p.options.retired + 2 * slot + 1, gen * (H / G::N));
            __syncthreads();
        }
        store_gate<P>(p, acc, tile.rows, base, col, scales);
    } else {
        scale_down<P>(acc, scales);
        if constexpr (Staged) {
            routed_staged_store<ProjectRows, G::N, P>(p, acc, tile.rows, col, memory, descriptor, peer);
        } else {
            const int warp = threadIdx.x / 32;
            const int column = col * P::NWarps + warp / P::MWarps;
            const int panel = warp % P::MWarps * 16 * P::MPanels;
            routed_store<P::MPanels, Early>(p, acc.block, tile.rows, idx * Rows, column,
                                              threadIdx.x % 32, panel, descriptor, peer);
        }
    }
}

template <typename G>
constexpr int shared_columns = std::max(std::max(2 * I, H) / G::N,
                                        (G::M + G::Threads / 32 - 1) / (G::Threads / 32));

template <typename G>
__device__ __forceinline__ void shared_work(const Launch& p, int teams) {
    constexpr int Gates = 2 * I / G::N, Down = H / G::N;
    constexpr int Warps = G::Threads / 32;
    extern __shared__ __align__(128) uint8_t memory[];
    trace_unit(p, 3);
    auto& q = queues(p);
    // Each team owns a disjoint, strided set of M tiles and a private
    // gate/quantization barrier. A partial last tile belongs to just one team.
    const int team = int(blockIdx.x) % teams;
    const int column = int(blockIdx.x) / teams;
    const int width = int(gridDim.x) / teams;
    const int tiles = (p.tokens + G::M - 1) / G::M;
    const int count = (tiles - team + teams - 1) / teams;
    for (int j = column; j < count * Gates; j += width) {
        run_shared_tile<true, G::M, typename G::SharedGate, G::Cycles>(
            p, team + (j / Gates) * teams, j % Gates, teams, memory);
        isa::wait_stores();
        __syncthreads();
    }
    if (column < count * Gates && !threadIdx.x)
        arrive(q.se_gate_done + team);
    const int last = team + (count - 1) * teams;
    const int rows = (count - 1) * G::M + min(G::M, p.tokens - last * G::M);
    const int producers = min(width, (rows + Warps - 1) / Warps);
    // Start with CTAs that skipped the last partial gate wave.
    const int tail = (count * Gates) % width;
    const int producer = column >= tail ? column - tail : column + width - tail;
    if (producer < producers) {
        if (!threadIdx.x)
            wait_for(q.se_gate_done + team, min(width, count * Gates));
        __syncthreads();
        for (int row = producer * Warps + threadIdx.x / 32; row < rows; row += producers * Warps) {
            const int tile = team + (row / G::M) * teams;
            const int r = tile * G::M + row % G::M;
            quantize_row<true>(p.shared_act + int64_t(r) * I, p.shared_mid + int64_t(r) * I, p.shared_mid_sf + r);
        }
        isa::wait_stores();
        __syncthreads();
        if (!threadIdx.x)
            arrive(q.se_quant_done + team);
    }
    // Let weight loads run while the activation loader waits for its team.
    for (int j = column; j < count * Down; j += width) {
        run_shared_tile<false, G::M, typename G::SharedDown, 1>(
            p, team + (j / Down) * teams, j % Down, teams, memory, q.se_quant_done + team, producers);
        __syncthreads();
    }
}

template <typename G>
__global__ void shared_kernel(Launch p, int teams) {
    shared_work<G>(p, teams);
}

// W1 tickets are issued in tile-major order. Column zero is always
// claimed before any consumer of the same tile, and all readers of the
// previous generation have been issued before it can wait for them.
template <int Rows, int Columns>
__device__ __forceinline__ void refill_input(const Launch& p, int idx, int ring) {
    const int slot = idx % ring, gen = idx / ring;
    if (!threadIdx.x)
        wait_for(p.options.retired + 2 * slot, gen * Columns);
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
        isa::release_device(p.tile_ready + slot, uint32_t(gen + 1) * Rows);
}

enum class Refill { None, Pending, Active };

template <int Height, bool Assist = false, bool OrderExperts = false, bool FromShared = false>
__global__ __launch_bounds__(TileGeometry<Height>::Threads, 1) void compute(Launch p, int workers, Refill refill) {
    constexpr int Rows = slot_rows<Height>;
    constexpr int L1 = 2 * I / tile_n<Height>, L2 = H / tile_n<Height>;
    constexpr int ShortRows = TileGeometry<Height>::ShortRows;
    extern __shared__ __align__(128) uint8_t memory[];
    __shared__ uint32_t ticket;
    __shared__ Schedule plan;
    __shared__ int short_tile;
    __shared__ bool last;
    auto& q = queues(p);
    if constexpr (FromShared) {
        shared_work<RefillPlan<Height>>(p, 1);
    } else {
        trace_unit(p, Assist ? 4 : 1);
    }
    if (!threadIdx.x) {
        wait_for(&q.metadata, next_epoch(p));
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
            project_tile<Height, First, decltype(height)::value>(
                p, idx, col, CacheTile ? tile : load_tile(idx), memory);
        };
        const int live = ShortRows < Rows ? tile_rows(idx, tile) : Rows;
        // A busy sender can receive very few tokens. Keep its M80 slot
        // and ready credits, but compute just one panel when it fits.
        if constexpr (Height == 80) {
            if (live <= 16) {
                run(std::integral_constant<int, 16>{});
                return tile;
            }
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
        __syncthreads();
        if (ticket >= total)
            break;
        if (ticket < w1_count) {
            const int job = int(ticket);
            const int idx = job / L1, col = job % L1;
            const int slot = idx % ring;
            if constexpr (!Assist && !FromShared) {
                if (idx >= ring && !col)
                    refill_input<Rows, L1>(p, idx, ring);
            }
            const Tile tile = project(std::true_type{}, idx, col);
            isa::wait_stores();
            __syncthreads();
            if (!threadIdx.x) {
                // The last W1 column acquires all BF16 stores for this
                // generation. The next W1 tile can reuse the input slot now.
                const uint32_t prior = arrive(p.options.retired + 2 * slot);
                last = prior + 1 == uint32_t((idx / ring + 1) * L1);
                if (last && p.options.placement)
                    atomicAdd(&q.ready, 1u);
            }
            __syncthreads();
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
                    isa::release_device(p.finished_first + slot, uint32_t(idx / ring + 1));
            }
        } else {
            const int job = int(ticket - w1_count);
            int idx = plan.columns_first ? job % plan.tiles : job / L2;
            const int col = plan.columns_first ? job / plan.tiles : job % L2;
            if constexpr (ShortRefill<Height>) {
                // Rotate only W2 tickets. W1 keeps its original claim order.
                const int last = plan.tiles - 1;
                idx = idx == last ? short_tile : (idx >= short_tile ? idx + 1 : idx);
            }
            project(std::false_type{}, idx, col);
            // The ticket barrier protects shared memory on the next iteration.
            // Only a wrap needs an earlier barrier before retiring this slot.
            if (reuse) {
                __syncthreads();
                if (!threadIdx.x)
                    arrive(p.options.retired + 2 * (idx % ring) + 1);
            }
        }
    }
    isa::wait_remote_stores();
    __syncwarp();
    if (threadIdx.x % 32 == 0)
        isa::fence_system_uncached();
}

// All local kernels have retired at this join. Publish even from ranks with
// no tokens. Each output group acquires only the peers named by its slots.
template <int Threads>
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
                p.route_counts[lane] = 0;
            if (p.shared_x && lane < 2)
                q.se_gate_done[lane] = q.se_quant_done[lane] = 0;
            for (int peer = lane; peer < p.ranks; peer += 32)
                comm::publish_epoch(header(p, peer).outputs_ready + p.rank, epoch);
        }
    }
    combine_bulk_role<Threads, CompactDecode>(p, epoch);
}

struct Partition {
    unsigned dispatch_mask, compute_mask;
    int dispatch_units, compute_units;
};

// The mask names CE groups and a CU subset within each CE. Some physical
// units can be fused off. Subtract every possible hole from each partition
// when computing a lower bound for its resident population.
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
    // Keep the same masks across tile sizes and asymmetric batches.
    for (int i = 0; i < SP_MOE_DISPATCH_CES; ++i) {
        const unsigned bit = (CompactDecode && CompactExperts * 48 < 256 * TopK) ? (1u << (31 - __builtin_clz(compute_ce))) : (compute_ce & -compute_ce);
        dispatch_ce |= bit;
        compute_ce ^= bit;
    }
    const int width = __builtin_popcount(cu);
    const int d = width * __builtin_popcount(dispatch_ce);
    const int c = width * __builtin_popcount(compute_ce);
    const int holes = d + c - units;
    if (holes < 0 || d <= holes || c <= holes)
        return hggcErrorInvalidConfiguration;
    out = {cu | dispatch_ce, cu | compute_ce, d - holes, c - holes};
    return hggcSuccess;
}

inline hggcError_t bind(const void* fn, unsigned mask) {
    return hggcFuncSetAttribute(fn, hggcFuncAttributeDispatchMask, int(mask));
}

constexpr int CompactDispatchBlocks = 8 * SP_MOE_DISPATCH_CES;

// A single warp can rank all the local experts and compute both prefixes.
constexpr bool CanOrderExperts = CompactDecode && CompactExperts <= 32;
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
            auto helper = reinterpret_cast<const void*>(compute<Rows, true, OrderExperts>);
            if (auto err = configure_role(helper, part.dispatch_mask, part.dispatch_units,
                                          G::Threads, G::Bytes, budget.helper); err != hggcSuccess)
                return err;
        }
        auto main = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts>);
        return configure_role(main, part.compute_mask, part.compute_units, G::Threads, G::Bytes, budget.routed);
    };
    constexpr bool ordered = Rows == 80 && M80Order != ExpertOrder::Natural;
    if (auto err = configure_queue(std::bool_constant<ordered>{}); err != hggcSuccess)
        return err;
    if constexpr (CanOrderExperts && (Rows == 64 || Rows == 96 || Rows == 128)) {
        if (auto err = configure_queue(std::true_type{}); err != hggcSuccess)
            return err;
    }
    // All SE variants for this routed shape must fit the shared CTA budget.
    auto configure_shared = [&](auto shape) {
        using Plan = decltype(shape);
        return configure_role(reinterpret_cast<const void*>(shared_kernel<Plan>), part.compute_mask,
                              part.compute_units, Plan::Threads, Plan::Bytes, budget.shared);
    };
    if constexpr (InlineRefill<Rows>) {
        using Plan = RefillPlan<Rows>;
        static_assert(G::Threads == Plan::Threads && G::Bytes >= Plan::Bytes);
        auto assist = reinterpret_cast<const void*>(compute<Rows, false, ordered, true>);
        if (auto err = configure_role(assist, part.compute_mask, part.compute_units, G::Threads,
                                      G::Bytes, budget.shared); err != hggcSuccess)
            return err;
    }
    if constexpr (Rows != 80) {
        if (auto err = configure_shared(S{}); err != hggcSuccess)
            return err;
    }
    if constexpr (Rows == 16 && CompactDecode)
        return configure_shared(WideShared{});
    if constexpr (Rows == 128 && CanOrderExperts)
        return configure_shared(TallShared{});
    return hggcSuccess;
}

// Calibration happens once per workspace before capture. CE splits have
// distinct JIT modules so changing one cannot retarget another graph.
inline hggcError_t configure_all(FP8GridConfig& grids, int show) {
    Partition part{};
    if (auto err = partition(part); err != hggcSuccess)
        return err;
    // For wide expert sets, sample the helper partition during SE setup.
    if constexpr (CompactDecode && CompactExperts > 32)
        if (auto err = bind(reinterpret_cast<const void*>(make_silu_table), part.dispatch_mask); err != hggcSuccess)
            return err;
    grids.dispatch_units = part.dispatch_units;
    grids.compute_units = part.compute_units;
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
        std::printf("[SP MoE] dispatch=%08x compute+shared+finalize=%08x dispatch_units_min=%d compute_units_min=%d\n",
                    part.dispatch_mask, part.compute_mask, grids.dispatch_units, grids.compute_units);
        std::fflush(stdout);
    }
    if constexpr (CanOrderExperts && H % 2560 == 0) {
        if (auto err = bind(reinterpret_cast<const void*>(finalize<320>), part.compute_mask); err != hggcSuccess)
            return err;
    }
    if constexpr (CompactDecode && H % 1280 == 0) {
        if (auto err = bind(reinterpret_cast<const void*>(finalize<160>), part.compute_mask); err != hggcSuccess)
            return err;
    }
    return bind(reinterpret_cast<const void*>(finalize<128>), part.compute_mask);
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
    // Only concurrent users of the compute partition need the common
    // residency bound. A rank with no local SE can use its full routed grid.
    const int grid = has_se ? std::min(budget.routed, budget.shared) : budget.routed;
    const bool compact = compact_routes_enabled(p);
    const bool parallel_dispatch = Rows == 80 || (compact && PullGroups<Rows> != 0);
    // For sparse M16 tiles, use a full CE of pulls once the return
    // grid has enough five-warp groups to keep the reduction busy.
    const bool narrow_dispatch = compact && Rows == 16 && H % 1280 == 0 &&
                                 (has_se || p.tokens * TopK <= 2 * CompactExperts) &&
                                 p.tokens * (H / 1280) >= 32;
    const int tiles = (p.tokens + S::M - 1) / S::M;
    // M48 through M80 use a single SE team. The other grids can use two
    // when there are enough SE tiles and at least one routed CTA remains.
    constexpr int max_teams = (Rows <= 32 || Rows > 80) ? 2 : 1;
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
    // With one SE team, target one CTA per gate column on M64 and M80.
    constexpr int width = Rows == 64 || Rows == 80 ? 2 * I / S::N : shared_columns<S>;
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
        // Two pull CTAs per dispatch unit cover the medium tiles.
        // Additional pulls compete with each other for outstanding loads.
        const bool limited = Rows <= 80 || (has_se && Order == ExpertOrder::ShortFirst);
        const int pulls = std::min(budget.dispatch, limited ? 2 * p.options.grids.dispatch_units :
                                   CompactDispatchBlocks);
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
    // SE joins the routed queue inline or through a separate refill, never both.
    if (has_se) {
        if (auto err = hggcStreamWaitEvent(p.options.shared_stream, start, 0); err != hggcSuccess)
            return err;
        auto launch_shared = [&] {
            if constexpr (InlineRefill<Rows>) {
                if (Rows == 80 || (short_gate && p.tokens <= ShortShared::M)) {
                    compute<Rows, false, OrderExperts, true><<<dense, G::Threads, G::Bytes, p.options.shared_stream>>>(
                        p, workers, Refill::Active);
                    return hggcGetLastError();
                }
            }
            shared_kernel<S><<<dense, S::Threads, S::Bytes, p.options.shared_stream>>>(p, teams);
            if (auto err = hggcGetLastError(); err != hggcSuccess || skip_refill)
                return err;
            compute<Rows, false, OrderExperts><<<dense, G::Threads, G::Bytes, p.options.shared_stream>>>(
                p, workers, Refill::Active);
            return hggcGetLastError();
        };
        if (auto err = launch_shared(); err != hggcSuccess)
            return err;
        if (auto err = hggcEventRecord(p.options.shared_done, p.options.shared_stream); err != hggcSuccess)
            return err;
    }
    compute<Rows, false, OrderExperts><<<workers, G::Threads, G::Bytes, side>>>(p, workers, refill);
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
        compute<Rows, true, OrderExperts><<<helper_blocks, G::Threads, G::Bytes, stream>>>(p, workers, refill);
        if (auto err = hggcGetLastError(); err != hggcSuccess)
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
    switch (routed_rows(p)) {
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
            // Start the longest experts while SE still occupies part of
            // the compute grid. Its refill CTAs can pick up shorter tails.
            if constexpr (CanOrderExperts) {
                if (p.shared_x && compact_routes_enabled(p))
                    return launch_roles<64, ExpertOrder::LongFirst>(p, stream, side, start, done);
            }
            return launch_roles<64>(p, stream, side, start, done);
        case 80:
            if constexpr (CompactDecode)
                return launch_roles<80, M80Order>(p, stream, side, start, done);
            return hggcErrorInvalidConfiguration;
        case 96:
            if constexpr (CanOrderExperts) {
                if (p.tokens > 0 && compact_routes_enabled(p)) {
                    if (p.tokens <= SharedPlan<96>::M)
                        return launch_roles<96, ExpertOrder::ShortFirst>(p, stream, side, start, done);
                    return launch_roles<96, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
            }
            return launch_roles<96>(p, stream, side, start, done);
        case 128:
            if constexpr (CanOrderExperts) {
                if (p.shared_x && compact_routes_enabled(p) &&
                    p.tokens > SharedPlan<128>::M && p.tokens <= TallShared::M)
                    return launch_roles<128, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
            }
            return launch_roles<128>(p, stream, side, start, done);
        default: return launch_roles<192>(p, stream, side, start, done);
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
