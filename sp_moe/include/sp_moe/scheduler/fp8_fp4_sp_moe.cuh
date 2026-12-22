#pragma once

#include <sp_moe/layout/fp8_fp4_sp_moe.cuh>

namespace sp_moe {

// Compact dispatch elects one publisher per grid. Both dispatch paths
// publish metadata when the routing tables are ready for this epoch.
struct Queues {
    uint32_t start, arrived, tiles, metadata, active, peak, shallow, total;
    uint32_t ticket, ready;
    // At most two independent shared-expert teams can advance concurrently.
    uint32_t se_gate_done[2], se_quant_done[2];
    uint32_t pull;
    uint32_t short_end;  // One past the last short tile, or the tile count if none.
};
static_assert(sizeof(Queues) <= 16 * sizeof(uint32_t));

__device__ __forceinline__ Queues& queues(const Launch& p) {
    return *reinterpret_cast<Queues*>(p.role_meta);
}

constexpr int CompactRanks = MaxRanks, CompactExperts = Experts / CompactRanks;
enum class ExpertOrder { Natural, ShortFirst, LongFirst };
constexpr bool CompactDecode = (MaxRanks == 8 || MaxRanks == 16 || MaxRanks == 32) &&
    Experts % MaxRanks == 0 && CompactExperts <= 64 && TopK <= 8 &&
    H % 1024 == 0 && I % 256 == 0;

template <int Rows>
constexpr int dispatch_threads = !CompactDecode ? 512 : 32 * (
    Rows == 16 ? 8 : Rows == 32 ? 24 : 32);

// When two short projections cover the expert, move the split point
// without changing the number of slots or the pitch used by W2.
template <int Rows>
__device__ __forceinline__ int first_tile_rows(int count) {
    if constexpr (Rows == 64 || Rows == 80 || Rows == 96) {
        constexpr int short_rows = Rows == 64 ? 48 : 64;
        if (count > Rows && count <= 2 * short_rows)
            return short_rows;
    }
    return Rows;
}

__host__ __device__ __forceinline__ bool compact_routes_enabled(const Launch& p) {
    return CompactDecode && p.ranks == CompactRanks;
}

// A low local token count does not bound the number of remote rows.
// Keep narrow N128 tasks and share each weight load across a taller slot.
template <int Height>
constexpr int slot_rows = Height == 16 && CompactDecode ? (CompactExperts > 32 ? 32 : 48) : Height;

template <int Rows>
constexpr int tile_n = Rows == 16 ? 128 : 256;

// A 512-thread CTA moves 16 rows per pass. M48 uses two stripes so
// tiles with at most 32 rows never have to retire an empty third stripe.
template <int Rows>
constexpr int PullGroups = (Rows == 32 || Rows == 48) ? 2 : Rows == 80 ? 5 : Rows == 96 ? 6 :
                           (Rows == 64 || Rows == 128) ? 4 : 0;

// One ordered ticket stream makes each dependent W1 claim precede its W2
// claim, including when shared experts occupy part of the compute grid.
struct Schedule {
    int tiles, first, pairs;
    bool columns_first;
};

__device__ __forceinline__ int ceil_div(int n, int d) {
    return (n + d - 1) / d;
}

template <int Height, bool OrderExperts>
__device__ __forceinline__ Schedule schedule(const Launch& p, const Queues& q, int workers) {
    constexpr int Rows = slot_rows<Height>;
    constexpr int L1 = 2 * I / tile_n<Height>, L2 = H / tile_n<Height>;
    const int tiles = int(isa::load_bypass(&q.tiles));
    const int peak = int(isa::load_bypass(&q.peak));
    // One tile per active expert fits the natural W1-then-W2 order without ring reuse.
    if constexpr (Height == 16 && Rows > 2 * Height && !OrderExperts) {
        if (peak <= Rows && tiles <= p.options.ring_rows / Rows)
            return {tiles, tiles * L1, 0, false};
    }
    const int active = int(isa::load_bypass(&q.active));
    const int waves = ceil_div(tiles * L1, workers);
    const int first_l2 = ceil_div(ceil_div(workers, L2) * L1, workers);
    const int excess = max(L1 - L2, 0);
    const int interleave = min(waves, max(first_l2, ceil_div(L1 + (tiles - 1) * excess, workers) + 1));
    int warmup = interleave;
    bool columns_first = false;
    if (tiles <= p.options.ring_rows / Rows) {
        warmup = waves;
        if (tiles >= 2 && active == 1)
            columns_first = tiles >= 8;
        else if (peak <= 3 * Rows && isa::load_bypass(&q.shallow)) {
            if (tiles - active >= active)
                warmup -= min(waves - interleave, ceil_div(tiles * excess, workers));
        } else if (peak >= 2 * Rows) {
            warmup = interleave;
        }
    }
    // Single-tile experts have no W1 weights to reuse. For large tiles
    // consume W2 as soon as the dependency bound permits. Keep three
    // warmup waves for the ordered queue with shorter tiles.
    if (tiles <= p.options.ring_rows / Rows && tiles == active) {
        if constexpr (Rows == 128 && CompactDecode)
            warmup = interleave;
        else if constexpr (OrderExperts)
            warmup = min(warmup, max(interleave, 3));
    }
    const int first = warmup == waves ? tiles * L1 : min(tiles * L1, warmup * workers);
    return {tiles, first, min(tiles * L1 - first, tiles * L2), columns_first};
}

inline int routed_rows(const Launch& p) {
    const int t = p.tokens;
    // Estimate M from this rank's outgoing routes per local expert.
    // Actual receive counts are available only after the rank exchange.
    if constexpr (CompactDecode) {
        if (p.ranks == CompactRanks) {
            const int rows = (t * TopK + CompactExperts - 1) / CompactExperts;
            // Select the M16 grid for light local work. Received tiles can span multiple panels.
            if (rows <= 8) return 16;
            if (rows <= 16) return 32;
            if (rows <= 32) return 48;
            // Near the M64 boundary many experts need a second weight pass.
            // A five-panel slot absorbs those rows without another CTA.
            if (rows < 56) return 64;
            if (rows <= 64) return 80;
            if (rows <= 80) return 96;
            return rows <= 128 ? 128 : 192;
        }
    }
    // For other geometries, estimate work from routed rows per local expert.
    const int64_t assigned = int64_t(t) * TopK;
    const int local = Experts / p.ranks;
    const int64_t unit = 128ll * local;
    if (t <= 2) return 16;
    if (t <= 4) return 32;
    if (t <= 8) return !p.shared_x && assigned > 2 * local ? 96 : 64;
    if (assigned * I > 1024 * unit) return p.shared_x && t <= 256 ? 128 : 192;
    if (t <= 32) return 96;
    const int64_t work = (assigned + 64ll * local) * I;
    if (t <= 256 && p.shared_x) return work >= 2560 * unit ? 128 : 96;
    if (t <= 256 && int64_t(t) * I > 2048ll * 128) return 128;
    return work > 2048 * unit ? 128 : 96;
}

}  // namespace sp_moe
