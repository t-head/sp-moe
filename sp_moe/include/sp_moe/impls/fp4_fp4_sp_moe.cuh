#pragma once

#include <sp_moe/scheduler/fp4_fp4_sp_moe.cuh>
#include <sp_moe/epilogue/fp4_fp4_sp_moe.cuh>
#include <sp_moe/common/block_mma.cuh>

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace sp_moe {

template <bool First, int Rows, typename Project, int Cycles>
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
        const auto acc = P::template run<true, Cycles, !First>(
            a, b, rows, reinterpret_cast<typename P::Stage*>(memory), ready, expected);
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
        static_assert(Local <= (1 << ExpertBits) && Peers <= 32 && Threads / Peers >= Inline);
        __shared__ uint32_t heads[Peers][Inline], inbox[Peers];
        const auto* ids = reinterpret_cast<const int64_t*>(p.peers[p.rank] + p.id_offset);
        const int t = threadIdx.x;
        const int routes = p.tokens * TopK;
        uint32_t word = 0;
        if (routes <= Limit) {
            // Only warp zero accesses sent and heads for inline packets.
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
                if (t < Peers) {
                    const unsigned size = sent[t];
                    word = size << 24;
                    #pragma unroll
                    for (int j = 0; j < Inline; ++j)
                        if (j < size)
                            word |= heads[t][j] << (j * EntryBits);
                }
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
            q.active = q.peak = q.shallow = q.ticket = q.ready = q.pull = 0;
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
    const auto* ids = reinterpret_cast<const int64_t*>(p.peers[p.rank] + p.id_offset);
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
            q.ticket = q.ready = q.pull = 0;
            owner_epoch = epoch;
        } else {
            wait_for(&q.metadata, epoch);
            owner_epoch = 0;
        }
    }
    __syncthreads();
    const uint32_t epoch = owner_epoch;
    if (!epoch)
        return;
    constexpr int Team = DispatchThreads / Peers;
    const int src = t / Team;
    const auto* in = route_bank(p, p.rank, src, epoch);
    const auto packet = RoutePacket::exchange<DispatchThreads>(p, epoch, src, sent);
    const int n = packet.size();
    // Reuse each lane's first route for both the histogram and scatter.
    const int lane_in_team = t % Team;
    const uint32_t first_entry = lane_in_team < n ? packet.entry(in, lane_in_team) : 0;
    if (lane_in_team < n)
        atomicAdd(count + (first_entry >> ReturnPeerShift), 1u);
    for (int i = lane_in_team + Team; i < n; i += Team)
        atomicAdd(count + (isa::load_bypass(in + i) >> ReturnPeerShift), 1u);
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
        const int first = first_tile_rows<Rows>(rows);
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
    // The tile queue pulls directly from return_rows. Only the row
    // queue, including ring reuse, needs a second index of live routes.
    const int tiles = wave_sums[0][1] + (Waves == 2 ? wave_sums[Waves - 1][1] : 0);
    const int total = wave_sums[0][0] + (Waves == 2 ? wave_sums[Waves - 1][0] : 0);
    const bool need_index = tiles > p.options.ring_rows / Rows ||
                            (!Groups && !light_pull<DispatchThreads>(tiles, total));
    auto scatter = [&](uint32_t entry, int row) {
        const int e = entry >> ReturnPeerShift;
        const int first = first_tile_rows<Rows>(count[e]);
        const int dest = base[e] * Rows + row + (row >= first ? Rows - first : 0);
        if (need_index) {
            // Keep the complete return descriptor and the padded row.
            // Bit 31 is free because the workspace validates signed row indices.
            const bool last = row + 1 == count[e] || row + 1 == first;
            const uint64_t task = (uint64_t(encode_return_row(src, entry & ReturnSlotMask)) << 32) |
                                  (uint32_t(last) << 31) | uint32_t(dest);
            isa::store_bypass(p.route_index + starts[e] + row, task);
        }
        isa::store_bypass(p.return_rows + dest, encode_return_row(src, int(entry & ReturnSlotMask)));
    };
    for (int i = lane_in_team; i < n; i += Team) {
        const uint32_t entry = i < Team ? first_entry : isa::load_bypass(in + i);
        scatter(entry, atomicAdd(cursor + (entry >> ReturnPeerShift), 1u));
    }
    isa::wait_stores();
    __syncthreads();
    if (t == 0)
        isa::release_device(&q.metadata, epoch);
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

// The row queue credits any padding to the final live row. Both queues
// release W1 only after the corresponding stores have drained.
template <int Height, int DispatchThreads = dispatch_threads<Height>, ExpertOrder Order = ExpertOrder::Natural>
__global__ void dispatch(Launch p, int blocks) {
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

namespace mma {

template <int M, int N, int KBytes, int ChunkBytes, int StageCount, int RowPanels, int ScaleStride = M>
struct FP4Project : BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels> {
    using Shape = BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels>;
    using Result = typename Shape::Result;
    using Atom = MmaAtom<true, false>;

    static constexpr int Slices = Shape::Chunk / Atom::KBytes;
    struct alignas(128) Stage {
        uint8_t a[M * Shape::Chunk];
        uint4 packets[Shape::NWarps * Slices * MXWeightWords<false>];
        uint16_t sa[Slices * M];
    };
    static constexpr int ScratchBytes = sizeof(Stage) * Shape::Stages;

    template <bool StageReady, int CycleCount, bool TileReady, bool Compact>
    __device__ __forceinline__ static Result run(const uint8_t* a, const uint16_t* sa, const uint4* b,
                                                int rows, Stage* stages, const uint32_t* ready_columns,
                                                uint32_t ready_epoch, uint32_t origin) {
        constexpr int weight_words = MXWeightWords<Compact>;
        using Activation = copy::ActivationCopy<M, Shape::Chunk, KBytes, ScaleStride, true, Shape::KGroups>;
        auto slot_for = [&](int k) -> Stage& { return stages[k % Shape::Stages]; };
        const int warp = int(isa::first_lane(threadIdx.x / 32));
        const int warp_m = warp % Shape::MWarps;
        const int warp_n = warp / Shape::MWarps;
        const int lane = threadIdx.x % 32;

        a = uniform_address(a);
        b = uniform_address(b);
        rows = isa::first_lane(rows);
        sa = uniform_address(sa);
        uint32_t observed = 0;
        auto issue = [&](int k, Stage& stage) {
            // Load weights independently of the activation warp's readiness check.
            if (warp > 0 && warp <= Shape::NWarps / 2) {
                constexpr int words = 2 * Slices * weight_words;
                constexpr int width = M >= 32 && Shape::NWarps >= 4 && Shape::Chunk == 64 ? 64 : copy_width<words>;
                copy::WeightCopy<words, Shape::KGroups, width, true>::issue(stage.packets, b, warp - 1, k);
            }
            isa::schedule_boundary();
            if (warp == 0) {
                if constexpr (StageReady) {
                    // N512 publishes two K128 fragments per bit. Narrower gate
                    // CTAs publish one or more bits for each activation load.
                    static_assert(N == 128 || N == 256 || N == 512);
                    constexpr int parts = N == 512 ? 1 : (256 / N) * (Shape::Chunk / 64);
                    static_assert(32 % parts == 0);
                    const int offset = k * (Shape::Chunk / 64) * 256 / N;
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
                } else if constexpr (TileReady) {
                    if (k == 0)
                        wait_tile(ready_columns, ready_epoch);
                }
                Activation::issue(stage, a, sa, rows, k);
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
            const auto* pair_base = stage.packets + (warp_n / 2) * 2 * Slices * weight_words;
            // Both K64 slices of a compact K128 packet use the same scale
            // word. Load it once before fetching the activation fragments.
            uint32_t compact_scales = 0;
            if constexpr (Compact && Slices == 2)
                compact_scales = reinterpret_cast<const uint32_t*>(pair_base + 4 * Shape::BWords)[lane];
            #pragma unroll
            for (int slice = 0; slice < Slices; ++slice) {
                uint4 av[RowPanels];
                // One transposed b16 load gives each group of four lanes the
                // scale pairs for four M16 panels. Duplicate panel zero for
                // unused selectors so even a short final tile stays in bounds.
                static_assert(RowPanels <= 4);
                const int panel = (lane >> 1) & 3;
                const int scale_row = (warp_m * RowPanels + (panel < RowPanels ? panel : 0)) * 16 + (lane & 1) * 8;
                const uint32_t asf = isa::load_transposed_b16(stage.sa + slice * M + scale_row);
                #pragma unroll
                for (int m = 0; m < RowPanels; ++m) {
                    const int row = (warp_m * RowPanels + m) * 16;
                    av[m] = Activation::load(stage.a, row, slice);
                }
                const auto* packet = pair_base + (slice / 2) * 4 * weight_words;
                const int weight_step = (warp_n % 2) * 2 + slice % 2;
                uint32_t bsf = 0;
                // Each lane supplies one N16 panel. The MMA B selector
                // broadcasts it within the group, including for full scales.
                const auto* sf = reinterpret_cast<const uint32_t*>(packet + 4 * Shape::BWords);
                if constexpr (Compact) {
                    const uint32_t packed = Slices == 2 ? compact_scales : sf[lane];
                    bsf = ((packed >> (2 * weight_step)) & 0x03030303u) + origin;
                } else {
                    bsf = sf[weight_step * 32 + lane];
                }
                #pragma unroll
                for (int n = 0; n < Shape::NPanels; ++n) {
                    const uint4 bv = packet[weight_step * Shape::BWords + n * 32 + lane];
                    #pragma unroll
                    for (int m = 0; m < RowPanels; ++m)
                        Atom::fma(result.block[m][n], av[m], bv, asf, bsf, m, n);
                }
            }
        };
        constexpr int Step = Shape::Stages * CycleCount;
        constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
        for (int base = 0; base < Steady; base += Step) {
            #pragma unroll
            for (int slot = 0; slot < Step; ++slot) {
                isa::wait_group<Ahead - 1>();
                __syncthreads();
                const int k = base + slot;
                issue(k + Ahead, slot_for(slot + Ahead));
                compute(k);
                isa::schedule_boundary();
            }
        }
        #pragma unroll
        for (int k = Steady; k < Shape::KGroups; ++k) {
            if (k + Ahead <= Shape::KGroups)
                isa::wait_group<Ahead - 1>();
            else
                isa::wait_all();
            __syncthreads();
            if (k + Ahead < Shape::KGroups)
                issue(k + Ahead, slot_for(k + Ahead));
            compute(k);
            isa::schedule_boundary();
        }
        return result;
    }
};

}  // namespace mma

// Routed and shared compute
template <int Rows>
struct TileGeometry {
    // Two N128 gate tasks produce one K128 activation fragment.
    // An N512 gate task produces two fragments at once.
    static constexpr int N = tile_n<Rows>;
    static constexpr int Stages = N == 512 ? 2 : 3;
    // Keep eight warps for M32 with either N256 or N512.
    // M48 and M64 use four warps, one per N64 column stripe.
    // Four M warps on M192 keep each lane at 96 FP32 accumulators
    // and let all three M16 panels share one transposed scale load.
    static constexpr int Panels = (Rows == 48 || Rows == 64) ? Rows / 16 :
                                  N == 512 ? 2 : Rows <= 32 ? 1 : Rows == 192 ? 3 : Rows / 32;
    static constexpr int Chunk = 64;
    using Gate = mma::FP4Project<Rows, N, H / 2, Chunk, Stages, Panels>;
    using Down = mma::FP4Project<Rows, N, I / 2, Chunk, Stages, Panels>;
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

// An extra stage hides weight latency on the M128 schedule without
// reserving additional CTAs for shared work.
template <int Rows>
using SharedPlan = std::conditional_t<Rows == 16, SharedGeometry<32, 128, 2, 4, 1>,
                   std::conditional_t<Rows == 32, SharedGeometry<128, 128, 2, 2, 1>,
                   std::conditional_t<Rows <= 64, SharedGeometry<128, 128, 4, 3, 1>,
                                      SharedGeometry<128, 256, 4, Rows == 128 ? 4 : 3, 2>>>>;

// Match local SE work independently of the routed row pitch. A short
// batch can use a wider N stripe, while a tall one can reuse the weights
// for all rows in one pass on the M96 and M128 routed schedules.
using ShortShared = SharedGeometry<64, 256, 2, 3, 1>;
using TallShared = SharedGeometry<192, 128, 4, 3, 1>;
using PairedShared = SharedGeometry<256, 128, 4, 4, 2>;

template <int Height, bool First, int ProjectRows = slot_rows<Height>>
__device__ __forceinline__ void project_tile(const Launch& p, int idx, int col, uint8_t* memory, int rows) {
    constexpr int Rows = slot_rows<Height>;
    using G = TileGeometry<Height>;
    constexpr int K = First ? H / 2 : I / 2;
    constexpr int Panels = ProjectRows / (16 * G::Gate::MWarps);
    // The extra M panels must fit the same scratch allocation as M16.
    constexpr int Stages = ProjectRows > Height ? 2 : G::Stages;
    using P = mma::FP4Project<ProjectRows, G::N, K, G::Chunk, Stages, Panels, Rows>;
    static_assert(P::Threads == G::Threads && P::ScratchBytes <= G::Bytes);
    // Keep the single-panel M128 path at one pipeline cycle.
    constexpr int Cycles = Rows == 96 || (Rows == 128 && Panels > 1) ? 2 : 1;
    constexpr int Columns = (First ? 2 * I : H) / G::N;
    const int warp = threadIdx.x / 32;
    const int ring = p.options.ring_rows / Rows;
    const int slot = idx % ring;
    const int gen = idx / ring;
    const Tile tile{isa::load_bypass(&p.tiles[idx].expert), rows};
    const int base = slot * Rows;
    const int64_t packet = (int64_t(tile.expert) * Columns + col) * P::NWarps;
    const auto* a = (First ? p.grouped_x : p.mid) + int64_t(base) * K;
    const auto* scales = reinterpret_cast<const uint16_t*>(First ? p.grouped_sf : p.mid_sf)
                         + int64_t(base) * (K / 32);
    const auto* weights = First ? p.w1 : p.w2;
    const auto* origins = First ? p.options.w1_origins : p.options.w2_origins;
    const uint32_t* ready = First ? p.tile_ready + slot : p.finished_first + slot * MaskWords;
    // M128 interleaves W2 with live W1 producers. Let its activation
    // loader acquire the K fragments directly, avoiding a CTA-wide check.
    constexpr bool Snapshot = !First && Rows != 128;
    __shared__ uint32_t complete;
    if constexpr (Snapshot) {
        if (!threadIdx.x) {
            const uint32_t flip = -(uint32_t(gen) & 1u);
            constexpr int cols = 2 * I / G::N;
            uint32_t all = 1u;
            #pragma unroll
            for (int word = 0; word < (cols + 31) / 32; ++word) {
                const uint32_t bits = (word + 1) * 32 <= cols ? 0xffffffffu : (1u << (cols % 32)) - 1u;
                const uint32_t value = isa::acquire_device(ready + word) ^ flip;
                all &= (value & bits) == bits;
            }
            complete = all;
        }
        __syncthreads();
    }
    auto project = [&](auto compact) {
        constexpr bool Narrow = decltype(compact)::value;
        constexpr int Words = mma::MXWeightWords<Narrow>;
        const auto* b = weights + packet * (K / 32) * Words;
        const uint32_t origin = Narrow ? isa::load_bypass(origins + packet / 2 + warp / P::MWarps / 2) : 0u;
        if constexpr (Snapshot) {
            if (complete)
                return P::template run<false, 1, false, Narrow>(
                    a, scales, b, tile.rows, reinterpret_cast<typename P::Stage*>(memory),
                    nullptr, 0, origin);
        }
        return P::template run<!First, Cycles, First, Narrow>(
            a, scales, b, tile.rows, reinterpret_cast<typename P::Stage*>(memory),
            ready, First ? uint32_t((gen + 1) * Rows) : uint32_t(gen), origin);
    };
    auto result = origins ? project(std::true_type{}) : project(std::false_type{});
    const int column = col * P::NWarps + warp / P::MWarps;
    const int panel = warp % P::MWarps * 16 * Panels;
    if constexpr (First) {
        if (gen) {
            if (!threadIdx.x)
                wait_for(p.options.retired + 2 * slot + 1, gen * (H / G::N));
            __syncthreads();
        }
        activate<Rows, Panels>(p, result.block, tile.rows, base, panel, column);
    } else if constexpr (G::N >= 256 && P::ScratchBytes >= ProjectRows * G::N * sizeof(bf16)) {
        routed_staged_store<ProjectRows, G::N, P>(p, result, tile.rows, idx * Rows, col, memory);
    } else {
        // For N128 each warp can return its own fragments directly.
        routed_store<Panels>(p, result.block, tile.rows, idx * Rows, column, threadIdx.x % 32, panel);
    }
}

template <typename G>
constexpr int shared_columns = std::max(std::max(2 * I, H) / G::N,
                                        (G::M + G::Threads / 32 - 1) / (G::Threads / 32));

template <typename G>
__global__ void shared_kernel(Launch p, int teams) {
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
            p, team + (j / Gates) * teams, j % Gates, memory);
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
            quantize_shared_row(p, tile * G::M + row % G::M);
        }
        isa::wait_stores();
        __syncthreads();
        if (!threadIdx.x)
            arrive(q.se_quant_done + team);
    }
    // Let weight loads run while the activation loader waits for its team.
    for (int j = column; j < count * Down; j += width) {
        run_shared_tile<false, G::M, typename G::SharedDown, 1>(
            p, team + (j / Down) * teams, j % Down, memory, q.se_quant_done + team, producers);
        __syncthreads();
    }
}

// A large local SE batch can receive very few routed rows. Skip unused
// panels in both projections without changing the ring pitch or readiness.
template <int Height, bool First, bool OrderExperts>
__device__ __forceinline__ void project_live_rows(const Launch& p, int idx, int col, uint8_t* memory) {
    constexpr int ShortRows = short_rows<Height>;
    constexpr int SmallRows = Height == 128 && OrderExperts ? 16 * TileGeometry<Height>::Gate::MWarps : ShortRows;
    const int rows = isa::load_bypass(&p.tiles[idx].rows);
    if (ShortRows == slot_rows<Height> || rows > ShortRows)
        project_tile<Height, First>(p, idx, col, memory, rows);
    else if (SmallRows < ShortRows && rows <= SmallRows)
        project_tile<Height, First, SmallRows>(p, idx, col, memory, rows);
    else
        project_tile<Height, First, ShortRows>(p, idx, col, memory, rows);
}

template <int Height, bool Assist = false, bool OrderExperts = false>
__global__ void compute(Launch p, int workers, bool refill) {
    constexpr int Rows = slot_rows<Height>;
    constexpr int L1 = 2 * I / tile_n<Height>, L2 = H / tile_n<Height>;
    extern __shared__ __align__(128) uint8_t memory[];
    __shared__ uint32_t ticket;
    __shared__ Schedule plan;
    auto& q = queues(p);
    trace_unit(p, Assist ? 4 : 1);
    if (!threadIdx.x) {
        wait_for(&q.metadata, next_epoch(p));
        plan = schedule<Height, OrderExperts>(p, q, workers);
    }
    __syncthreads();
    const int ring = p.options.ring_rows / Rows;
    const bool reuse = plan.tiles > ring;
    if (!plan.tiles || (Assist && reuse))
        return;
    const uint32_t total = plan.tiles * (L1 + L2);
    // A full static assignment leaves no work for refill CTAs. On a
    // longer queue they can reach W2 before the main grid starts, so
    // let them claim the first W1 jobs too. Wrap also needs ordered claims.
    const bool can_refill = p.shared_x && p.tokens && total > uint32_t(workers);
    const int ticket_base = reuse || can_refill ? 0 : workers;
    for (int round = 0;; ++round) {
        if (!threadIdx.x) {
            if (!Assist && !refill && ticket_base && !round)
                ticket = blockIdx.x;
            else
                ticket = ticket_base + atomicAdd(&q.ticket, 1u);
        }
        __syncthreads();
        if (ticket >= total)
            break;
        // W1 warmup, then W2/W1 pairs, then the remaining W2 columns.
        const int pos = int(ticket) - plan.first;
        const bool first = pos < 0 || (pos < 2 * plan.pairs && (pos & 1));
        if (first) {
            const int job = pos < 0 ? int(ticket) : plan.first + pos / 2;
            const int idx = job / L1, col = job % L1;
            const int slot = idx % ring;
            project_live_rows<Height, true, OrderExperts>(p, idx, col, memory);
            isa::wait_stores();
            __syncthreads();
            if (!threadIdx.x) {
                // Each column owns one bit. Add in even generations and
                // subtract in odd ones. No carry crosses a live column.
                const uint32_t bit = 1u << (col % 32);
                arrive(p.finished_first + slot * MaskWords + col / 32,
                       (idx / ring) & 1 ? 0u - bit : bit);
                // Count retired tiles for dispatch slot reuse and optional overlap checks.
                if (reuse || p.options.placement) {
                    const uint32_t prior = arrive(p.options.retired + 2 * slot);
                    if (p.options.placement && (prior + 1) % L1 == 0)
                        atomicAdd(&q.ready, 1u);
                }
            }
        } else {
            const int job = pos < 2 * plan.pairs ? pos / 2 : pos - plan.pairs;
            const int idx = plan.columns_first ? job % plan.tiles : job / L2;
            const int col = plan.columns_first ? job / plan.tiles : job % L2;
            project_live_rows<Height, false, OrderExperts>(p, idx, col, memory);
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

constexpr int CompactDispatchBlocks = 8;

template <int Rows>
constexpr int GridIndex = Rows == 16 ? 0 : Rows == 32 ? 1 : Rows == 48 ? 2 :
                          Rows == 64 ? 3 : Rows == 96 ? 4 : Rows == 128 ? 5 : 6;

// A single warp can rank all the local experts and compute both prefixes.
constexpr bool CanOrderExperts = CompactDecode && CompactExperts <= 32;
// The paired SE tile is reachable only if the routed schedule can exceed M96 by then.
constexpr bool CanPairShared = CanOrderExperts && SP_MOE_DISPATCH_CES == 1 &&
                               PairedShared::M * TopK > MaxM96Rows * CompactExperts;

template <int Rows>
inline hggcError_t configure(const Partition& part, FP4BlockBudget& budget) {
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
    if (auto err = bind(reinterpret_cast<const void*>(dispatch<Rows>), part.dispatch_mask); err != hggcSuccess)
        return err;
    auto configure_queue = [&](auto order) {
        constexpr bool OrderExperts = decltype(order)::value;
        if constexpr (CompactDecode && PullGroups<Rows> != 0) {
            constexpr auto order_kind = OrderExperts ? ExpertOrder::LongFirst : ExpertOrder::Natural;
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
            auto helper = reinterpret_cast<const void*>(compute<Rows, true, OrderExperts>);
            if (auto err = configure_role(helper, part.dispatch_mask, part.dispatch_units,
                                          G::Threads, G::Bytes, budget.helper); err != hggcSuccess)
                return err;
        }
        auto main = reinterpret_cast<const void*>(compute<Rows, false, OrderExperts>);
        return configure_role(main, part.compute_mask, part.compute_units, G::Threads, G::Bytes, budget.routed);
    };
    if (auto err = configure_queue(std::false_type{}); err != hggcSuccess)
        return err;
    if constexpr (CanOrderExperts && (Rows == 96 || Rows == 128)) {
        if (auto err = configure_queue(std::true_type{}); err != hggcSuccess)
            return err;
    }
    // All SE variants for this routed shape must fit the shared CTA budget.
    auto configure_shared = [&](auto shape) {
        using Plan = decltype(shape);
        return configure_role(reinterpret_cast<const void*>(shared_kernel<Plan>), part.compute_mask,
                              part.compute_units, Plan::Threads, Plan::Bytes, budget.shared);
    };
    if (auto err = configure_shared(S{}); err != hggcSuccess)
        return err;
    if constexpr (Rows == 32)
        return configure_shared(ShortShared{});
    if constexpr (Rows == 48)
        return configure_shared(SharedPlan<16>{});
    if constexpr (Rows == 128 && CanPairShared) {
        if (auto err = configure_shared(PairedShared{}); err != hggcSuccess)
            return err;
    }
    if constexpr ((Rows == 96 || Rows == 128) && CanOrderExperts)
        return configure_shared(TallShared{});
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
    int grid = has_se ? std::min(budget.routed, budget.shared) : budget.routed;
    const bool compact = compact_routes_enabled(p);
    // At one to two rows per expert, a short queue leaves little work
    // for a second wave. Move one eighth of the static wave to dynamic
    // claims so that faster CTAs can pick up the remaining tiles.
    if constexpr (Rows == 16 && CompactDecode) {
        if (compact && CompactExperts * (H / G::N) <= 2 * grid &&
            p.tokens * TopK >= CompactExperts && p.tokens * TopK <= 2 * CompactExperts)
            grid = grid * 7 / 8;
    }
    const bool parallel_dispatch = compact && PullGroups<Rows> != 0 && (Rows != 48 || has_se);
    // For sparse M16 tiles, use a full CE of pulls once the return
    // grid has enough five-warp groups to keep the reduction busy.
    const bool narrow_dispatch = compact && Rows == 16 && H % 1280 == 0 &&
                                 (has_se || p.tokens * TopK <= 2 * CompactExperts) &&
                                 p.tokens * (H / 1280) >= 32;
    const int tiles = (p.tokens + S::M - 1) / S::M;
    // A 2+1 split leaves one team idle for the last tile. One full-width
    // team covers three tiles in three passes on the single-CE schedule.
    const bool single = SP_MOE_DISPATCH_CES == 1 && Rows == 128 && S::M == 128 && compact && tiles == 3;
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
    if constexpr (Rows == 128 && CanPairShared && S::M > SharedPlan<128>::M) {
        // A full SE wave can starve routed work. Spread the larger projection
        // over two passes for M192 and three for M256.
        constexpr int passes = S::M == TallShared::M ? 2 : 3;
        width = (std::max(gates, H / S::N) + passes - 1) / passes;
    } else if constexpr (SP_MOE_DISPATCH_CES == 1 && Rows == 128 && S::M == 128) {
        // With one dispatch CE, leave room for routed work while tokens
        // arrive. Target three gate passes per team, up to full width.
        if (compact && teams == 2)
            width = std::min(width, (gates * tiles + 3 * teams - 1) / (3 * teams));
    } else if constexpr (Rows == 32 && S::M == ShortShared::M) {
        // Estimate one routed tile per local expert. On a long queue,
        // spread the shared projection over three passes to free routed slots.
        if (compact && CompactExperts * (2 * I / G::N) > 3 * grid)
            width = (width + 2) / 3;
    } else if constexpr (Rows == 32 || Rows == 48) {
        // One gate stripe per CTA for a single tile. Balance a pair
        // of tiles over three passes before the quantization barrier.
        width = tiles == 2 ? (2 * gates + 2) / 3 : gates;
    }
    const int dense = teams ? teams * std::min(width, (grid - 1) / teams) : 0;
    const int workers = grid - dense;
    if (parallel_dispatch) {
        // Use up to two pull CTAs per dispatch unit for two- and
        // three-stripe tiles. A short M48 batch needs only half a grid.
        const bool limited = Rows <= 48 || (has_se && Order == ExpertOrder::ShortFirst);
        const int pulls = Rows == 48 && p.tokens <= S::M / 2 ? CompactDispatchBlocks / 2 :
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
    // SE never executes routed work. A separate launch on the same stream
    // joins the dynamic queue after all SE writes have retired.
    if (has_se) {
        if (auto err = hggcStreamWaitEvent(p.options.shared_stream, start, 0); err != hggcSuccess)
            return err;
        shared_kernel<S><<<dense, S::Threads, S::Bytes, p.options.shared_stream>>>(p, teams);
        if (auto err = hggcGetLastError(); err != hggcSuccess)
            return err;
        compute<Rows, false, OrderExperts><<<dense, G::Threads, G::Bytes, p.options.shared_stream>>>(p, workers, true);
        if (auto err = hggcGetLastError(); err != hggcSuccess)
            return err;
        if (auto err = hggcEventRecord(p.options.shared_done, p.options.shared_stream); err != hggcSuccess)
            return err;
    }
    compute<Rows, false, OrderExperts><<<workers, G::Threads, G::Bytes, side>>>(p, workers, false);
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
        const int refill = parallel_dispatch ? CompactDispatchBlocks : 0;
        helper_blocks = std::max(resident, narrow_dispatch ? 20 : refill);
        compute<Rows, true, OrderExperts><<<helper_blocks, G::Threads, G::Bytes, stream>>>(p, workers, false);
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
    // Ten warps share one owner check for 2560 output elements.
    if constexpr (Order != ExpertOrder::Natural && H % 2560 == 0) {
        int groups = p.tokens * (H / 2560);
        // For long queues the same CTAs can reduce more than one token
        // group using the grid stride in combine_bulk_role.
        if constexpr (Order == ExpertOrder::LongFirst)
            groups = std::min(groups, 8 * p.options.grids.compute_units);
        finalize<320><<<groups, 320, 0, stream>>>(p);
        return hggcGetLastError();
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
            if (p.shared_x && p.tokens > 0 && p.tokens <= ShortShared::M)
                return launch_roles<32, ExpertOrder::Natural, ShortShared>(p, stream, side, start, done);
            return launch_roles<32>(p, stream, side, start, done);
        case 48:
            // Keep the routed receive pitch even for a single short SE tile.
            if (p.shared_x && p.tokens <= SharedPlan<16>::M)
                return launch_roles<48, ExpertOrder::Natural, SharedPlan<16>>(p, stream, side, start, done);
            return launch_roles<48>(p, stream, side, start, done);
        case 64: return launch_roles<64>(p, stream, side, start, done);
        case 96:
            if constexpr (CanOrderExperts) {
                if (p.tokens > 0 && compact_routes_enabled(p)) {
                    if (p.tokens <= SharedPlan<96>::M)
                        return launch_roles<96, ExpertOrder::ShortFirst>(p, stream, side, start, done);
                    if (p.shared_x && p.tokens <= TallShared::M)
                        return launch_roles<96, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
                    return launch_roles<96, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
            }
            return launch_roles<96>(p, stream, side, start, done);
        case 128:
            if constexpr (CanOrderExperts) {
                if (p.shared_x && compact_routes_enabled(p) && p.tokens > SharedPlan<128>::M) {
                    if (p.tokens <= TallShared::M)
                        return launch_roles<128, ExpertOrder::LongFirst, TallShared>(p, stream, side, start, done);
                    if constexpr (CanPairShared) {
                        if (p.tokens <= PairedShared::M)
                            return launch_roles<128, ExpertOrder::LongFirst, PairedShared>(p, stream, side, start, done);
                    }
                    return launch_roles<128, ExpertOrder::LongFirst>(p, stream, side, start, done);
                }
            }
            return launch_roles<128>(p, stream, side, start, done);
        default: return launch_roles<192>(p, stream, side, start, done);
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
