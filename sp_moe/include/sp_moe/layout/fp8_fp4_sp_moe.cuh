#pragma once

#include <sp_moe/common/types.cuh>
#include <cstddef>
#include <type_traits>

namespace sp_moe {

// Packed W4A8 v2 (sign-interleaved nibbles + rebased [0, 26] E8M0 scales).
// Compact appends a 128-byte version trailer after the stripe-origin footer so
// legacy v1 packed tensors fail shape validation cleanly instead of corrupting output.
constexpr uint32_t W4A8PackedMagic = 0x57344138u;  // "W4A8"
constexpr uint32_t W4A8PackedVersion = 2u;
constexpr int64_t W4A8CompactTrailerBytes = 128;

constexpr int64_t legacy_compact_expert_bytes(int n, int k) {
    const int64_t stripes = n / 128;
    return stripes * (k / 64) * (4096 + 64) + (stripes * 4 + 127) / 128 * 128;
}

// Each N128 x K64 packet contains 4096 FP4 bytes and 64 delta bytes, followed
// by the 128B-aligned stripe-origin footer and a 128B format-version trailer.
constexpr int64_t compact_expert_bytes(int n, int k) {
    return legacy_compact_expert_bytes(n, k) + W4A8CompactTrailerBytes;
}

struct FP8BlockBudget {
    int dispatch, routed, shared, helper;
};

struct FP8GridConfig {
    int dispatch_units, compute_units;
    FP8BlockBudget tiles[8];
};

struct FP8Options {
    uint32_t* retired;
    int ring_rows;
    int64_t routes_offset;
    FP8GridConfig grids;
    uint32_t* placement;
    float w1_inv_scale;
    float w2_inv_scale;
    bool w1_compact, w2_compact, fast_math, show_occupancy;
    hggcStream_t shared_stream;
    hggcEvent_t shared_done;
};

// Both the extension and hgcc compile this exact request layout.
struct FP8Launch {
    using ReturnRow = uint32_t;
    struct Tile {
        int expert;
        int rows;
    };

    uint8_t* const* peers;
    uint8_t* grouped_x;
    float* grouped_sf;
    ReturnRow* return_rows;
    Tile* tiles;
    uint8_t* mid;
    float* mid_sf;
    const uint4* w1;
    const uint4* w2;
    const uint8_t* shared_x;
    const float* shared_x_sf;
    const uint4* shared_w1;
    const float* shared_w1_sf;
    const uint4* shared_w2;
    const float* shared_w2_sf;
    bf16* shared_act;
    uint8_t* shared_mid;
    float* shared_mid_sf;
    bf16* shared_out;
    bf16* out;
    int* stats;
    const float* silu_table;
    uint64_t* route_index;
    uint32_t* route_counts;
    uint32_t* finished_first;
    uint32_t* tile_ready;
    uint32_t* role_meta;
    const bf16* input;
    const int64_t* topk_idx;
    const float* topk_weights;
    int64_t x_offset, sf_offset, return_offset;
    int rank, ranks, capacity, tokens;
    FP8Options options;
    float clamp;

    static constexpr uint64_t abi();
};

static_assert(std::is_standard_layout_v<FP8Launch> && std::is_trivially_copyable_v<FP8Launch>);

#define SP_MOE_FIELD(T, name) \
    layout.add(offsetof(T, name)); \
    layout.add_type<decltype(T::name)>()

constexpr uint64_t FP8Launch::abi() {
    LayoutHash layout;
    layout.add(8);
    layout.add(W4A8PackedVersion);
    layout.add_type<FP8Launch>();
    SP_MOE_FIELD(FP8Launch, peers);
    SP_MOE_FIELD(FP8Launch, grouped_x);
    SP_MOE_FIELD(FP8Launch, grouped_sf);
    SP_MOE_FIELD(FP8Launch, return_rows);
    SP_MOE_FIELD(FP8Launch, tiles);
    SP_MOE_FIELD(FP8Launch, mid);
    SP_MOE_FIELD(FP8Launch, mid_sf);
    SP_MOE_FIELD(FP8Launch, w1);
    SP_MOE_FIELD(FP8Launch, w2);
    SP_MOE_FIELD(FP8Launch, shared_x);
    SP_MOE_FIELD(FP8Launch, shared_x_sf);
    SP_MOE_FIELD(FP8Launch, shared_w1);
    SP_MOE_FIELD(FP8Launch, shared_w1_sf);
    SP_MOE_FIELD(FP8Launch, shared_w2);
    SP_MOE_FIELD(FP8Launch, shared_w2_sf);
    SP_MOE_FIELD(FP8Launch, shared_act);
    SP_MOE_FIELD(FP8Launch, shared_mid);
    SP_MOE_FIELD(FP8Launch, shared_mid_sf);
    SP_MOE_FIELD(FP8Launch, shared_out);
    SP_MOE_FIELD(FP8Launch, out);
    SP_MOE_FIELD(FP8Launch, stats);
    SP_MOE_FIELD(FP8Launch, silu_table);
    SP_MOE_FIELD(FP8Launch, route_index);
    SP_MOE_FIELD(FP8Launch, route_counts);
    SP_MOE_FIELD(FP8Launch, finished_first);
    SP_MOE_FIELD(FP8Launch, tile_ready);
    SP_MOE_FIELD(FP8Launch, role_meta);
    SP_MOE_FIELD(FP8Launch, input);
    SP_MOE_FIELD(FP8Launch, topk_idx);
    SP_MOE_FIELD(FP8Launch, topk_weights);
    SP_MOE_FIELD(FP8Launch, x_offset);
    SP_MOE_FIELD(FP8Launch, sf_offset);
    SP_MOE_FIELD(FP8Launch, return_offset);
    SP_MOE_FIELD(FP8Launch, rank);
    SP_MOE_FIELD(FP8Launch, ranks);
    SP_MOE_FIELD(FP8Launch, capacity);
    SP_MOE_FIELD(FP8Launch, tokens);
    SP_MOE_FIELD(FP8Launch, options);
    SP_MOE_FIELD(FP8Launch, clamp);

    layout.add_type<ReturnRow>();
    layout.add_type<Tile>();
    SP_MOE_FIELD(Tile, expert);
    SP_MOE_FIELD(Tile, rows);
    layout.add_type<FP8Options>();
    SP_MOE_FIELD(FP8Options, retired);
    SP_MOE_FIELD(FP8Options, ring_rows);
    SP_MOE_FIELD(FP8Options, routes_offset);
    SP_MOE_FIELD(FP8Options, grids);
    SP_MOE_FIELD(FP8Options, placement);
    SP_MOE_FIELD(FP8Options, w1_inv_scale);
    SP_MOE_FIELD(FP8Options, w2_inv_scale);
    SP_MOE_FIELD(FP8Options, w1_compact);
    SP_MOE_FIELD(FP8Options, w2_compact);
    SP_MOE_FIELD(FP8Options, fast_math);
    SP_MOE_FIELD(FP8Options, show_occupancy);
    SP_MOE_FIELD(FP8Options, shared_stream);
    SP_MOE_FIELD(FP8Options, shared_done);
    layout.add_type<FP8GridConfig>();
    SP_MOE_FIELD(FP8GridConfig, dispatch_units);
    SP_MOE_FIELD(FP8GridConfig, compute_units);
    SP_MOE_FIELD(FP8GridConfig, tiles);
    layout.add_type<FP8BlockBudget>();
    SP_MOE_FIELD(FP8BlockBudget, dispatch);
    SP_MOE_FIELD(FP8BlockBudget, routed);
    SP_MOE_FIELD(FP8BlockBudget, shared);
    SP_MOE_FIELD(FP8BlockBudget, helper);
    return layout.hash;
}
#undef SP_MOE_FIELD

}  // namespace sp_moe

// Only hgcc specializations have a model geometry and device addressing.
#ifdef SP_MOE_HIDDEN
#include <sp_moe/isa/memory.cuh>

namespace sp_moe {

using Launch = FP8Launch;
using Tile = Launch::Tile;
using ReturnRow = Launch::ReturnRow;

constexpr int H = SP_MOE_HIDDEN, I = SP_MOE_INTERMEDIATE;
#ifndef SP_MOE_MAX_RANKS
#define SP_MOE_MAX_RANKS 8
#endif
constexpr int Experts = SP_MOE_EXPERTS, TopK = SP_MOE_TOPK, MaxRanks = SP_MOE_MAX_RANKS;
// Pack (owner, route slot) in 32 bits for scalarized bulk return scatter.
constexpr int ReturnPeerShift = 26;
constexpr uint32_t ReturnSlotMask = (1u << ReturnPeerShift) - 1;
static_assert(MaxRanks <= (1 << (32 - ReturnPeerShift)));
constexpr int TileM = 16;

__device__ __forceinline__ uint4* return_row(const Launch& p, int row) {
    const uint32_t descriptor = isa::load_bypass(p.return_rows + row);
    const int owner = descriptor >> ReturnPeerShift;
    const int64_t slot = descriptor & ReturnSlotMask;
    return reinterpret_cast<uint4*>(p.peers[owner] + p.return_offset) + slot * (H / 8);
}

constexpr bool CacheReturnPeers = MaxRanks <= 32;

// Reserve four words per peer for the 16-byte ICN mapping probe. The
// W4A8 routing lists occupy their own double-buffered peer region.
struct Header {
    uint32_t arrivals[2][MaxRanks];
    uint32_t outputs_ready[MaxRanks];
    uint32_t reserved[MaxRanks];
};

__device__ __forceinline__ Header& header(const Launch& p, int rank) {
    return *reinterpret_cast<Header*>(p.peers[rank]);
}

__device__ __forceinline__ ReturnRow encode_return_row(int owner, int slot) {
    return (uint32_t(owner) << ReturnPeerShift) | uint32_t(slot);
}

}  // namespace sp_moe
#endif
