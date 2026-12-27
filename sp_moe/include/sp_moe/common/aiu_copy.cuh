#pragma once

#include <sp_moe/isa/aiu.cuh>
#include <sp_moe/isa/tc02.cuh>

namespace sp_moe::copy {

// A swizzled activation tile optionally carries per-K MX scales.
template <int Rows, int Chunk, int Stride, int ScaleStride, bool MX, int Groups>
struct ActivationCopy {
    static constexpr int Slices = Chunk / 32;

    template <bool RowsFirst = false, class Stage>
    __device__ __forceinline__ static void issue(Stage& stage, const uint8_t* a, const uint16_t* scales,
                                                int rows, int k) {
        auto issue_rows = [&]() {
            isa::copy_swizzled_rows<Rows, Chunk>(stage.a, a, rows, Stride, k * Chunk);
        };
        if constexpr (RowsFirst)
            issue_rows();
        if constexpr (MX)
            isa::copy_a_scales<Rows, Slices, ScaleStride>(stage.sa, scales, rows, k * Slices, Groups * Slices);
        if constexpr (!RowsFirst)
            issue_rows();
    }

    __device__ __forceinline__ static uint4 load(const uint8_t* tile, int row, int slice) {
        return isa::matrix_fragment<Chunk>(tile + row * Chunk + slice * 32);
    }
};

template <int Words, int Groups, int Width, bool Streaming>
struct WeightCopy {
    static_assert(Words * sizeof(uint4) % Width == 0);
    static constexpr int Height = Words * sizeof(uint4) / Width;

    __device__ __forceinline__ static void issue(uint4* stage, const uint4* b, int pair, int k) {
        isa::copy_linear_tile<Height, Streaming, Width, !Streaming>(
            stage + pair * Words, b + pair * Groups * Words, k * Height, Groups * Height);
    }
};

}  // namespace sp_moe::copy
