#pragma once

#include <sp_moe/layout/fp8_fp8_sp_moe.cuh>

namespace sp_moe {

// Compact dispatch elects one publisher per grid. Both dispatch paths
// publish metadata when the routing tables are ready for this epoch.
struct Queues {
    uint32_t start, arrived, tiles, metadata, active, peak, shallow, total;
    uint32_t w1_ticket;
    uint32_t ready;  // Completed W1 tiles when tracing.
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
// Up to two warps build expert/row prefixes and stable orderings (supports EP8 E=288 -> 36 local experts).
constexpr bool CanOrderExperts = CompactDecode && CompactExperts <= 64;

template <int Rows>
constexpr int dispatch_threads = !CompactDecode ? 512 : 32 * (
    Rows == 16 ? 8 : Rows == 32 ? 24 : 32);

template <int Height>
constexpr int short_rows = Height == 48 || Height == 64 ? 32 :
                           Height == 192 ? 128 :
                           Height == 96 || Height == 128 ? Height - 32 : Height;

// When two short projections cover the expert, move the split point
// without changing the number of slots or the pitch used by W2.
template <int Rows>
__device__ __forceinline__ int first_tile_rows(int count, int tiles) {
    if constexpr (Rows == 96 || Rows == 128) {
        constexpr int shorter = short_rows<Rows>;
        if (count > Rows && count <= 2 * shorter) {
            if (Rows == 128 && count <= 64 + shorter && tiles >= 2 * int(gridDim.x))
                return 64;
            return shorter;
        }
    } else if constexpr (Rows == 160) {
        if (count > 160 && count <= 256)
            return 128;
    } else if constexpr (Rows == 256) {
        if (count > 256 && count <= 384)
            return 192;
    }
    return Rows;
}

__host__ __device__ __forceinline__ bool compact_routes_enabled(const Launch& p) {
    return CompactDecode && p.ranks == CompactRanks;
}

// Blockwise uses N=256 for all heights (fused in-CTA 1x128 quant, Half-N at M=128 -> occ=2!).
// PTPC uses N=128 on sparse M16 and tall M256 (occ=2, 570 TFLOPS!), N=512 on M32, N=256 on M48..M160.
template <int Height>
constexpr int slot_rows = Height == 16 && CompactDecode ? (Blockwise ? 32 : (CompactExperts > 32 ? 48 : 64)) :
                          Height == 128 && CanOrderExperts && !Blockwise ? 160 :
                          Height == 192 && CanOrderExperts ? (Blockwise ? 128 : 256) :
                          (Height == 192 && Blockwise) ? 128 : Height;

template <int Rows>
constexpr int tile_n = Blockwise ? 256 :
                       (Rows == 16 || Rows == 192) ? 128 :
                       (Rows == 32 && H % 512 == 0 && (2 * I) % 512 == 0) ? 512 : 256;

// Size each slot for the narrowest W1 bitmask (Blockwise uses 1 bit per 1x128 output group; PTPC uses a single ready counter).
constexpr int MaskWords = Blockwise ? (I / 128 + 31) / 32 : 1;

// A 512-thread CTA moves 16 rows per pass. Divide M48, M96 into single-pass stripes;
// M128 uses 4 groups (32 rows/group); M160 uses 5 groups (32 rows/group); M256 uses 8 groups (32 rows/group).
template <int Rows>
constexpr int PullGroups = Rows == 32 ? 2 : Rows == 48 ? 3 :
                           Rows == 96 ? 6 :
                           (Rows == 128 && CanOrderExperts && !Blockwise) ? 5 :
                           (Rows == 192 && CanOrderExperts && !Blockwise) ? 8 :
                           (Rows == 64 || Rows == 128 || (Rows == 192 && Blockwise)) ? 4 : 0;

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
    // On ring wrap, start alternating at the minimum dependency lead so
    // previous generations retire in time.
    constexpr int excess = L1 > L2 ? L1 - L2 : 0;
    const int lead = L1 + (tiles - 1) * excess;
    if (tiles > p.options.ring_rows / Rows)
        return {tiles, lead, false};
    const bool columns_first = tiles >= 8 && active == 1;
    // When W1 and W2 have equal column counts (e.g. glm5.3-flash: 2*I == H == 4096),
    // let the first full compute wave run W1 before releasing 1/4 of claims to W2 (zero W2 spin-wait!).
    if constexpr (L1 <= L2) {
        if (columns_first)
            return {tiles, lead, true};
        const int first = min(tiles * L1, max(lead, workers));
        return {tiles, first, false};
    }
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
    if (!columns_first) {
        if constexpr (Rows == 128 && CompactDecode) {
            if (tiles == active || (SP_MOE_DISPATCH_CES == 1 && p.shared_x && compact_routes_enabled(p)))
                warmup = interleave;
        } else if constexpr (OrderExperts) {
            if (tiles == active)
                warmup = min(warmup, max(interleave, 3));
        }
    }
    const int first = warmup == waves ? tiles * L1 : min(tiles * L1, warmup * workers);
    return {tiles, first, columns_first};
}

inline int routed_rows(const Launch& p) {
    const int t = p.tokens;
    if constexpr (CompactDecode) {
        if (p.ranks == CompactRanks) {
            const int rows = (t * TopK + CompactExperts - 1) / CompactExperts;
            if constexpr (Blockwise) {
                if (rows <= 8) return 16;
                if (rows <= 20) return 32;
                if (rows <= 36) return 48;
                if (rows <= 56) return 64;
                if (rows <= MaxM96Rows || rows >= 384) return 96;
                return 128;
            } else {
                if (rows <= 3) return 16;
                if (rows <= 20) return 32;
                if (rows <= 36) return 48;
                if (rows <= 56) return 64;
                if (rows <= MaxM96Rows) return 96;
                if constexpr (CanOrderExperts) {
                    if (rows >= 153)
                        return 192;
                }
                return 128;
            }
        }
    }
    if (t <= 2) return 16;
    if (t <= 8) return 32;
    if (t <= 16) return 48;
    if (t <= 32) return 64;
    if (t <= 64) return 96;
    return 128;
}

}  // namespace sp_moe
