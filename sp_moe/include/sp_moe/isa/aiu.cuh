#pragma once

#include <sp_moe/common/types.cuh>

namespace sp_moe::isa {

template <int Rows, bool Rt = false, int Width = 128, bool L2Cache = false>
__device__ __forceinline__ void copy_linear_tile(void* dst, const void* src, int y = 0, int height = Rows) {
    const uint32_t address = uint32_t(__cvta_generic_to_shared(dst));
    if constexpr (Rt) {
        asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::256B.padz.linear.b8 "
                     "[%0], [%1], {%2,%8,%4}, {%2,%3,%4}, {%5,%6}, {%7,%9,%7}, %7;"
                     :: "r"(address), "l"(src), "r"(Width), "r"(Rows), "r"(1),
                        "l"(uint64_t(Width)), "l"(uint64_t(Width) * height),
                        "r"(0), "r"(height), "r"(y) : "memory");
    } else if constexpr (L2Cache) {
        asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.L2::256B.padz.linear.b8 "
                     "[%0], [%1], {%2,%8,%4}, {%2,%3,%4}, {%5,%6}, {%7,%9,%7}, %7;"
                     :: "r"(address), "l"(src), "r"(Width), "r"(Rows), "r"(1),
                        "l"(uint64_t(Width)), "l"(uint64_t(Width) * height),
                        "r"(0), "r"(height), "r"(y) : "memory");
    } else {
        asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8 "
                     "[%0], [%1], {%2,%8,%4}, {%2,%3,%4}, {%5,%6}, {%7,%9,%7}, %7;"
                     :: "r"(address), "l"(src), "r"(Width), "r"(Rows), "r"(1),
                        "l"(uint64_t(Width)), "l"(uint64_t(Width) * height),
                        "r"(0), "r"(height), "r"(y) : "memory");
    }
}

template <int TileRows, int Chunk>
__device__ __forceinline__ void copy_swizzled_rows(uint8_t* dst, const uint8_t* src, int rows, int stride, int x = 0) {
    const uint32_t address = __cvta_generic_to_shared(dst);
    const uint64_t row_bytes = stride;
    const uint64_t bytes = row_bytes * rows;
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.L2::256B.padz.swzl.b8 "
                 "[%0], [%1], {%10,%3,%4}, {%2,%5,%4}, {%6,%7}, {%11,%8,%8}, %9;"
                 :: "r"(address), "l"(src), "r"(Chunk), "r"(rows), "r"(1), "r"(TileRows),
                    "l"(row_bytes), "l"(bytes), "r"(0), "r"(Chunk == 128 ? 0 : 1), "r"(stride), "r"(x) : "memory");
}

// A shorter projection can use a compact shared tile while the input
// scales still use the original row pitch in the dispatch ring.
template <int TileRows, int Slices, int ScaleStride = TileRows>
__device__ __forceinline__ void copy_a_scales(uint16_t* dst, const uint16_t* src, int live_rows,
                                              int y, int height) {
    const uint32_t address = __cvta_generic_to_shared(dst);
    constexpr uint64_t stride = ScaleStride * sizeof(uint16_t);
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
                 "[%0], [%1], {%2,%9,%4}, {%5,%3,%4}, {%6,%7}, {%8,%10,%8}, %8;"
                 :: "r"(address), "l"(src), "r"(live_rows), "r"(Slices), "r"(1), "r"(TileRows),
                    "l"(stride), "l"(stride * height), "r"(0), "r"(height), "r"(y) : "memory");
}

__device__ __forceinline__ void commit_group() {
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}

template <int Remaining>
__device__ __forceinline__ void wait_group() {
    asm volatile("ppu.cp.async.wait_group %0;" :: "n"(Remaining) : "memory");
}

__device__ __forceinline__ void wait_all() {
    asm volatile("ppu.cp.async.wait_all;" ::: "memory");
}

}  // namespace sp_moe::isa
