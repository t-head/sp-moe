#pragma once

#include <sp_moe/layout/fp4_fp4_sp_moe.cuh>

namespace sp_moe {

// Compact dispatch elects one publisher per grid. Both dispatch paths
// publish metadata when the routing tables are ready for this epoch.
struct Queues {
    uint32_t start, arrived, tiles, metadata, active, peak, shallow, total;
    uint32_t w1_ticket;
    uint32_t ready;      // Completed W1 tiles when tracing.
    // At most two independent shared-expert teams can advance concurrently.
    uint32_t se_gate_done[2], se_quant_done[2];
    uint32_t pull, w2_ticket;
};
static_assert(sizeof(Queues) <= 16 * sizeof(uint32_t));

__device__ __forceinline__ Queues& queues(const Launch& p) {
    return *reinterpret_cast<Queues*>(p.role_meta);
}

constexpr int CompactRanks = MaxRanks, CompactExperts = Experts / CompactRanks;
constexpr int MaxM96Rows = 80;
enum class ExpertOrder { Natural, ShortFirst, LongFirst };
constexpr bool CompactDecode = (MaxRanks == 8 || MaxRanks == 16 || MaxRanks == 32 || MaxRanks == 64) &&
    Experts % MaxRanks == 0 && CompactExperts <= 64 && TopK <= 8 &&
    H % 1024 == 0 && I % 256 == 0;
constexpr bool FewExperts = CompactDecode && CompactExperts <= 8;
// Up to two warps build expert/row prefixes and stable orderings.
constexpr bool CanOrderExperts = CompactDecode && CompactExperts <= 64;
constexpr bool DeepPipeline = SP_MOE_DEEP_PIPELINE;
// Use a narrow 2-warp M32 N128 tile for mid-sized compact local expert counts (9..32),
// and also for large expert counts (>32, e.g. EP8 E=384) with 2-stage occ=12.
constexpr bool NarrowMidN128 = CompactDecode && CompactExperts > 8 && CompactExperts <= 32;
constexpr bool NarrowM32N128 = CompactDecode && CompactExperts > 8;
// The header reserves at least eight peers. Only use CompactExperts for
// this schedule when it matches the actual number of experts per rank.
constexpr bool TallRoutedGate = SP_MOE_RANKS == CompactRanks && FewExperts &&
                                CompactExperts == TopK && SP_MOE_DISPATCH_CES == 1;

template <int Rows>
constexpr int dispatch_threads = !CompactDecode ? 512 : 32 * (
    Rows == 16 ? 8 : Rows == 32 ? 24 : 32);

template <int Height>
constexpr int short_rows = Height == 48 || Height == 64 ? 32 : Height == 192 ? 128 :
                           Height == 96 || Height == 128 ? Height - 32 : Height;

// When two short projections cover the expert, move the split point
// without changing the number of slots or the pitch used by W2.
template <int Rows>
__device__ __forceinline__ int first_tile_rows(int count, int tiles) {
    if constexpr (Rows == 96 || Rows == 128) {
        constexpr int shorter = short_rows<Rows>;
        if (count > Rows && count <= 2 * shorter) {
            // On longer queues start with M64 when the remainder fits in M96.
            // Keep the heavier projection first on short queues to trim the tail.
            if (Rows == 128 && count <= 64 + shorter && tiles >= 2 * int(gridDim.x))
                return 64;
            return shorter;
        }
    } else if constexpr (Rows == 160) {
        if (count > 160 && count <= 256)
            return 128;
    }
    return Rows;
}

__host__ __device__ __forceinline__ bool compact_routes_enabled(const Launch& p) {
    return CompactDecode && p.ranks == CompactRanks;
}

// A low local token count does not bound the number of remote rows.
// Keep narrow N128 tasks and share each weight load across a taller slot.
template <int Height>
constexpr int slot_rows = Height == 16 && CompactDecode ? 64 :
                          Height == 192 && CanOrderExperts ? 160 : Height;

template <int Rows>
constexpr int tile_n = Rows == 16 || (Rows == 192 && !CanOrderExperts) ||
                       (NarrowM32N128 && Rows == 32) ? 128 :
                       Rows == 32 && !DeepPipeline && H % 512 == 0 && (2 * I) % 512 == 0 ? 512 : 256;

// Size each slot for the narrowest W1 task.
constexpr int MaskWords = (I / 64 + 31) / 32;

// A 512-thread CTA moves 16 rows per pass. Divide M48, M96 and M160
// into single-pass stripes. M128 uses up to two passes per group.
template <int Rows>
constexpr int PullGroups = Rows == 32 ? 2 : Rows == 48 ? 3 :
                           Rows == 96 ? 6 : (Rows == 192 && CanOrderExperts) ? 10 :
                           (Rows == 64 || Rows == 128) ? 4 : 0;

// W1 and W2 always have separate queues. The lead controls the first W2 claim.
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
    const int active = int(isa::load_bypass(&q.active));
    // The k-th W2 claim needs all W1 columns through tile k / L2.
    // Cover any excess W1 columns up front. On wrap, start alternating
    // at this minimum lead so the previous generation can retire in time.
    constexpr int excess = L1 > L2 ? L1 - L2 : 0;
    const int lead = L1 + (tiles - 1) * excess;
    if (tiles > p.options.ring_rows / Rows)
        return {tiles, lead, false};
    const bool columns_first = tiles >= 8 && active == 1;
    // When W2 has at least as many columns as W1, one tile of lead
    // suffices. Only a wider W1 needs the wave tuning below.
    if constexpr (L1 <= L2)
        return {tiles, lead, columns_first};
    if (Height == 16 && tiles == active)
        return {tiles, tiles * L1, false};
    const int peak = int(isa::load_bypass(&q.peak));
    const int waves = ceil_div(tiles * L1, workers);
    const int first_l2 = ceil_div(ceil_div(workers, L2) * L1, workers);
    const int interleave = min(waves, max(first_l2, ceil_div(lead, workers) + 1));
    int warmup = waves;
    if (active != 1) {
        if (peak <= 3 * Rows && isa::load_bypass(&q.shallow)) {
            if (tiles - active >= active)
                warmup -= min(waves - interleave, ceil_div(tiles * excess, workers));
        } else if (peak >= 2 * Rows) {
            warmup = interleave;
        }
    }
    // On M128 with SE, a short overflow tile should not delay every W2
    // column until the end of W1. Keep column-first order for a single active expert.
    if (!columns_first) {
        if constexpr (Rows == 128 && CompactDecode) {
            if (tiles == active || (SP_MOE_DISPATCH_CES == 1 && p.shared_x && compact_routes_enabled(p)))
                warmup = interleave;
        } else if constexpr (OrderExperts) {
            if (tiles == active)
                warmup = min(warmup, max(interleave, 3));
        }
    }
    // Interleave W2 at the dependency limit for short M48 queues.
    // For longer queues preserve the W1 head start for weight reuse.
    if constexpr (Height >= 32 && Height <= 64) {
        if (p.shared_x && compact_routes_enabled(p) && !columns_first)
            warmup = Height == 48 && waves <= 6 ? interleave :
                     max(interleave, waves > 6 ? warmup - 1 : min(warmup, 3));
    }
    const int first = warmup == waves ? tiles * L1 : min(tiles * L1, warmup * workers);
    return {tiles, first, columns_first};
}

inline int routed_rows(const Launch& p) {
    const int t = p.tokens;
    // Estimate M from this rank's outgoing routes per local expert.
    // Actual receive counts are available only after the rank exchange.
    if constexpr (CompactDecode) {
        if (p.ranks == CompactRanks) {
            const int rows = (t * TopK + CompactExperts - 1) / CompactExperts;
            if (rows <= 4 || (!FewExperts && !NarrowMidN128 && p.shared_x && rows <= 8 && t <= 32)) return 16;
            // M32 uses N128 on NarrowM32N128, N256 with the deep pipeline, and N512 otherwise.
            // On >32 local experts with SE, batches >64 tokens switch to M48 so a single
            // M128xN128 SharedPlan<48> tile runs with 100% inline routed refill.
            if (rows <= (NarrowMidN128 && CompactExperts <= 12 ? 6 : 16) &&
                (DeepPipeline || NarrowMidN128 || (!FewExperts && (!p.shared_x || (t > 32 && t <= 64))))) return 32;
            if (!FewExperts && rows <= 32) return 48;
            if (rows <= 48) return 64;
            if constexpr (TallRoutedGate) {
                // Near M128, skew often forces another weight load. Switch half
                // a panel early into M160xN256 slots (splitting (160, 256] into two M128s).
                if (rows >= 120)
                    return 192;
            }
            // Allow a quarter-panel of skew near the limit of two short M96
            // projections. Switching earlier adds a tile for most experts.
            constexpr int paired = 2 * short_rows<96>;
            if (rows <= MaxM96Rows || (DeepPipeline && rows + TileM / 4 >= paired && rows <= paired))
                return 96;
            // Keep N256 on short expert lists. Allow one M16 panel of
            // skew: when two M128 slots may spill into a third, three M96
            // slots can cover the same work with a shorter tail.
            if constexpr (FewExperts)
                return rows > 2 * 128 - TileM && rows <= 3 * 96 - TileM ? 96 : 128;
            // Once the average fills M128, TallWide160 (M160 x N256, 4-stage)
            // reduces tile spills under skew and sustains high occupancy across T=128..1024+.
            constexpr int tall = slot_rows<192>;
            if (CanOrderExperts && rows >= 128)
                return 192;
            // With SE, fewer routed slots are available. Use the taller slot when it saves a tile.
            if (!p.shared_x || (rows + 127) / 128 == (rows + tall - 1) / tall) return 128;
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
