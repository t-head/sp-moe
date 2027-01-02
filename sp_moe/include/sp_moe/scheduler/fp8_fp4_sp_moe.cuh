#pragma once

#include <sp_moe/layout/fp8_fp4_sp_moe.cuh>

namespace sp_moe {

// Compact dispatch elects one publisher per grid. Both dispatch paths
// publish metadata when the routing tables are ready for this epoch.
struct Queues {
    uint32_t start, arrived, tiles, metadata, active, peak, shallow, total;
    uint32_t w1_ticket, w2_ticket, ready;
    // At most two independent shared-expert teams can advance concurrently.
    uint32_t se_gate_done[2], se_quant_done[2];
    uint32_t pull;
    uint32_t short_end;  // One past the last short tile, or the tile count if none.
};
static_assert(sizeof(Queues) == 17 * sizeof(uint32_t));

__device__ __forceinline__ Queues& queues(const Launch& p) {
    return *reinterpret_cast<Queues*>(p.role_meta);
}

constexpr int CompactRanks = MaxRanks, CompactExperts = Experts / CompactRanks;
enum class ExpertOrder { Natural, ShortFirst, LongFirst };
constexpr bool CompactDecode = (MaxRanks == 8 || MaxRanks == 16 || MaxRanks == 32 || MaxRanks == 64) &&
    Experts % MaxRanks == 0 && CompactExperts <= 64 && TopK <= 8 &&
    H % 1024 == 0 && I % 256 == 0;
// Up to 64 local experts can be ranked in TSM by one or two warps.
constexpr bool CanOrderExperts = CompactDecode && CompactExperts <= 64;

template <int Rows>
constexpr int dispatch_threads = (CompactDecode && Rows == 16) ? 256 : 512;

// Compact routes keep the physical slot pitch. Place full tiles first,
// then pack the suffix into shorter projections without adding any slots.
// For M192, keep greedy [192, ..., rem] so slight overflows above 192*k run
// full 564-TFLOPS M192 tiles plus a compact 32/64/128-row tail.
template <int Rows>
constexpr int short_rows = Rows == 64 ? 48 : (Rows == 80 || Rows == 96) ? 64 :
                           Rows == 128 ? 96 : Rows == 160 ? 128 : Rows;

template <int Rows>
__device__ __forceinline__ int short_start(int count) {
    constexpr int Short = short_rows<Rows>;
    if constexpr (Short < Rows) {
        const int nt = (count + Rows - 1) / Rows;
        const int n_short = min(nt, (nt * Rows - count) / (Rows - Short));
        return (nt - n_short) * Rows;
    }
    return count;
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
constexpr int PullGroups = (Rows == 32 || Rows == 48) ? 2 : Rows == 80 ? 5 :
                           (Rows == 96 || Rows == 192) ? 6 : (Rows == 64 || Rows == 128) ? 4 : 0;

// W1 and W2 use independent counters. The lead counts W1 claims before
// a worker may switch to W2, whose input still waits for row quantization.
struct Schedule {
    int tiles, first;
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
            return {tiles, tiles * L1, false};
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
        // Without slot reuse the M80 queue can claim all W1 tiles before W2.
        if (tiles >= 2 && active == 1)
            columns_first = tiles >= 8;
        else if (peak <= 3 * Rows && isa::load_bypass(&q.shallow)) {
            if (tiles - active >= active)
                warmup -= min(waves - interleave, ceil_div(tiles * excess, workers));
        } else if (peak >= 2 * Rows && Rows != 80) {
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
    return {tiles, first, columns_first};
}

template <int Rows>
constexpr int GridIndex = Rows == 16 ? 0 : Rows == 32 ? 1 : Rows == 48 ? 2 :
                          Rows == 64 ? 3 : Rows == 80 ? 4 : Rows == 96 ? 5 : Rows == 128 ? 6 : 7;

inline int routed_rows(const Launch& p) {
    const int t = p.tokens;
    // Estimate M from this rank's outgoing routes per local expert.
    // Actual receive counts are available only after the rank exchange.
    if constexpr (CompactDecode) {
        if (p.ranks == CompactRanks) {
            const int rows = (t * TopK + CompactExperts - 1) / CompactExperts;
            // Select M16 (N128) when experts are few (CompactExperts < 8) or routes
            // fit in inline RoutePacket (t*TopK <= 16); once experts >= 8 and routes > 16,
            // M32 (N256, ShortRows=16, 144 CTAs, 12-CTA dispatch) halves waves & activation loads.
            if (rows <= 8 && (CompactExperts < 8 || t * TopK <= 16)) return 16;
            if (rows <= 16) return 32;
            if (rows <= 32) return 48;
            // Check if all W1 columns for one tile per local expert fit
            // in one wave on the M80 grid.
            // Keep M48 only with headroom below 48 so random skew does not split experts.
            constexpr int gates = CompactExperts * (2 * I / tile_n<80>);
            const bool short_queue = gates <= p.options.grids.tiles[GridIndex<80>].routed;
            if (rows <= 64) {
                if (short_queue && rows <= 40) return 48;
                return rows < 56 ? 64 : 80;
            }
            if (rows <= 80) return 96;
            // Give M128 skew headroom for rows=96, and require enough M192 tiles
            // across local experts to saturate the 72-CTA M192 grid without
            // serializing W1 row quantization.
            if (rows <= 112 || CompactExperts * ((rows + 191) / 192) < 12) return 128;
            return 192;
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
