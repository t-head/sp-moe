#pragma once

#include <sp_moe/common/types.cuh>

namespace sp_moe::isa {

template <int Chunk>
__device__ __forceinline__ uint4 matrix_fragment(const uint8_t* src) {
    const uint64_t address = __cvta_generic_to_shared(src) / 16;
    uint4 result;
    asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 "
                 "{%0,%1,%2,%3}, [%4], %5, %6, %7;"
                 : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
                 : "l"(address), "r"(1), "r"(Chunk / 2), "r"(Chunk == 128 ? 0 : 1) : "memory");
    return result;
}

template <int Chunk>
__device__ __forceinline__ uint4 matrix_fragment_addr16(uint32_t addr16) {
    const uint64_t address = uint64_t(addr16);
    uint4 result;
    asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 "
                 "{%0,%1,%2,%3}, [%4], %5, %6, %7;"
                 : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
                 : "l"(address), "r"(1), "r"(Chunk / 2), "r"(Chunk == 128 ? 0 : 1) : "memory");
    return result;
}

__device__ __forceinline__ uint32_t load_transposed_b16(const uint16_t* src) {
    const uint32_t addr = __cvta_generic_to_shared(src);
    uint32_t result;
    asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];"
                 : "=r"(result) : "r"(addr) : "memory");
    return result;
}

__device__ __forceinline__ uint32_t load_transposed_b16_addr(uint32_t addr) {
    uint32_t result;
    asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];"
                 : "=r"(result) : "r"(addr) : "memory");
    return result;
}

// Each A or B fragment uses four 32-bit registers per lane: 32 MXFP4
// values at K64 or 16 FP8 values at K32. W4A8 uses E4M3 A and E5M2 B.
template <bool FP4, bool FP8_FP4 = false>
__device__ __forceinline__ void mma(float (&c)[8], uint4 a, uint4 b,
                                    uint32_t a_scale = 0, uint32_t b_scale = 0,
                                    int a_panel = 0, int b_panel = 0) {
    if constexpr (FP4) {
        asm("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, %18, %19, 0;"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]),
              "+r"(c[4]), "+r"(c[5]), "+r"(c[6]), "+r"(c[7])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
              "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w),
              "r"(a_scale), "r"(b_scale), "r"(a_panel), "r"(b_panel));
    } else {
        #define SP_MOE_FP8_MMA(format) \
        asm("ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3." format ".f32 " \
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, " \
            "{%0,%1,%2,%3,%4,%5,%6,%7};" \
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]), \
              "+r"(c[4]), "+r"(c[5]), "+r"(c[6]), "+r"(c[7]) \
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), \
              "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w))
        if constexpr (FP8_FP4)
            SP_MOE_FP8_MMA("e5m2");
        else
            SP_MOE_FP8_MMA("e4m3");
        #undef SP_MOE_FP8_MMA
    }
}

}  // namespace sp_moe::isa
