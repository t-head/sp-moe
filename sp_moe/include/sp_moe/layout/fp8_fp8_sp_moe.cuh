#pragma once

#include <sp_moe/common/types.cuh>
#include <cstddef>
#include <type_traits>

namespace sp_moe {

struct FP8W8BlockBudget {
    int routed, shared, helper;
};

struct FP8W8GridConfig {
    int dispatch_units, compute_units;
    FP8W8BlockBudget tiles[7];
};

struct FP8W8Options {
    uint32_t* retired;
    int ring_rows;
    bool show_occupancy;
    bool fast_math;
    int64_t routes_offset;
    FP8W8GridConfig grids;
    uint32_t* placement;
    hggcStream_t shared_stream;
    hggcEvent_t shared_done;
};

// Both the host extension and hgcc compile this exact request layout.
struct FP8W8Launch {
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
    bf16* mid_act;
    uint8_t* mid;
    float* mid_sf;
    const uint4* w1;
    const float* w1_sf;
    const uint4* w2;
    const float* w2_sf;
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
    FP8W8Options options;
    float clamp;

    static constexpr uint64_t abi();
};

static_assert(std::is_standard_layout_v<FP8W8Launch> && std::is_trivially_copyable_v<FP8W8Launch>);

#define SP_MOE_FIELD(T, name) \
    layout.add(offsetof(T, name)); \
    layout.add_type<decltype(T::name)>()

constexpr uint64_t FP8W8Launch::abi() {
    LayoutHash layout;
    layout.add(88);
    layout.add_type<FP8W8Launch>();
    SP_MOE_FIELD(FP8W8Launch, peers);
    SP_MOE_FIELD(FP8W8Launch, grouped_x);
    SP_MOE_FIELD(FP8W8Launch, grouped_sf);
    SP_MOE_FIELD(FP8W8Launch, return_rows);
    SP_MOE_FIELD(FP8W8Launch, tiles);
    SP_MOE_FIELD(FP8W8Launch, mid_act);
    SP_MOE_FIELD(FP8W8Launch, mid);
    SP_MOE_FIELD(FP8W8Launch, mid_sf);
    SP_MOE_FIELD(FP8W8Launch, w1);
    SP_MOE_FIELD(FP8W8Launch, w1_sf);
    SP_MOE_FIELD(FP8W8Launch, w2);
    SP_MOE_FIELD(FP8W8Launch, w2_sf);
    SP_MOE_FIELD(FP8W8Launch, shared_x);
    SP_MOE_FIELD(FP8W8Launch, shared_x_sf);
    SP_MOE_FIELD(FP8W8Launch, shared_w1);
    SP_MOE_FIELD(FP8W8Launch, shared_w1_sf);
    SP_MOE_FIELD(FP8W8Launch, shared_w2);
    SP_MOE_FIELD(FP8W8Launch, shared_w2_sf);
    SP_MOE_FIELD(FP8W8Launch, shared_act);
    SP_MOE_FIELD(FP8W8Launch, shared_mid);
    SP_MOE_FIELD(FP8W8Launch, shared_mid_sf);
    SP_MOE_FIELD(FP8W8Launch, shared_out);
    SP_MOE_FIELD(FP8W8Launch, out);
    SP_MOE_FIELD(FP8W8Launch, stats);
    SP_MOE_FIELD(FP8W8Launch, route_index);
    SP_MOE_FIELD(FP8W8Launch, route_counts);
    SP_MOE_FIELD(FP8W8Launch, finished_first);
    SP_MOE_FIELD(FP8W8Launch, tile_ready);
    SP_MOE_FIELD(FP8W8Launch, role_meta);
    SP_MOE_FIELD(FP8W8Launch, input);
    SP_MOE_FIELD(FP8W8Launch, topk_idx);
    SP_MOE_FIELD(FP8W8Launch, topk_weights);
    SP_MOE_FIELD(FP8W8Launch, x_offset);
    SP_MOE_FIELD(FP8W8Launch, sf_offset);
    SP_MOE_FIELD(FP8W8Launch, return_offset);
    SP_MOE_FIELD(FP8W8Launch, rank);
    SP_MOE_FIELD(FP8W8Launch, ranks);
    SP_MOE_FIELD(FP8W8Launch, capacity);
    SP_MOE_FIELD(FP8W8Launch, tokens);
    SP_MOE_FIELD(FP8W8Launch, options);
    SP_MOE_FIELD(FP8W8Launch, clamp);

    layout.add_type<ReturnRow>();
    layout.add_type<Tile>();
    SP_MOE_FIELD(Tile, expert);
    SP_MOE_FIELD(Tile, rows);
    layout.add_type<FP8W8Options>();
    SP_MOE_FIELD(FP8W8Options, retired);
    SP_MOE_FIELD(FP8W8Options, ring_rows);
    SP_MOE_FIELD(FP8W8Options, show_occupancy);
    SP_MOE_FIELD(FP8W8Options, fast_math);
    SP_MOE_FIELD(FP8W8Options, routes_offset);
    SP_MOE_FIELD(FP8W8Options, grids);
    SP_MOE_FIELD(FP8W8Options, placement);
    SP_MOE_FIELD(FP8W8Options, shared_stream);
    SP_MOE_FIELD(FP8W8Options, shared_done);
    layout.add_type<FP8W8GridConfig>();
    SP_MOE_FIELD(FP8W8GridConfig, dispatch_units);
    SP_MOE_FIELD(FP8W8GridConfig, compute_units);
    SP_MOE_FIELD(FP8W8GridConfig, tiles);
    layout.add_type<FP8W8BlockBudget>();
    SP_MOE_FIELD(FP8W8BlockBudget, routed);
    SP_MOE_FIELD(FP8W8BlockBudget, shared);
    SP_MOE_FIELD(FP8W8BlockBudget, helper);
    return layout.hash;
}
#undef SP_MOE_FIELD

}  // namespace sp_moe

// Only hgcc specializations have a model geometry and device addressing.
#ifdef SP_MOE_HIDDEN
#include <sp_moe/isa/memory.cuh>

namespace sp_moe {

using Launch = FP8W8Launch;
using Tile = Launch::Tile;
using ReturnRow = Launch::ReturnRow;

constexpr int H = SP_MOE_HIDDEN, I = SP_MOE_INTERMEDIATE;
#ifndef SP_MOE_MAX_RANKS
#define SP_MOE_MAX_RANKS 8
#endif
#ifndef SP_MOE_BLOCKWISE
#define SP_MOE_BLOCKWISE 0
#endif
#ifndef SP_MOE_SHARED_BLOCKWISE
#define SP_MOE_SHARED_BLOCKWISE SP_MOE_BLOCKWISE
#endif
constexpr int Experts = SP_MOE_EXPERTS, TopK = SP_MOE_TOPK, MaxRanks = SP_MOE_MAX_RANKS;
constexpr bool Blockwise = SP_MOE_BLOCKWISE != 0;
constexpr bool SharedBlockwise = SP_MOE_SHARED_BLOCKWISE != 0;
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

// Reserve four words per peer for the 16-byte ICN mapping probe. The
// routing lists occupy their own double-buffered peer region.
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
