#pragma once

#include <sp_moe/common/types.cuh>

namespace sp_moe::isa {

__device__ __forceinline__ uint8_t fp4_pair(float lo, float hi) {
    uint8_t packed;
    asm("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;"
        : "=c"(packed) : "f"(hi), "f"(lo));
    return packed;
}

__device__ __forceinline__ uint16_t fp8_pair(float lo, float hi) {
    uint16_t result;
    asm("ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(result) : "f"(hi), "f"(lo));
    return result;
}

__device__ __forceinline__ uint32_t e5m2_quad(float x0, float x1, float x2, float x3) {
    uint32_t packed;
    asm volatile("{\n"
                 ".reg .b16 lo, hi;\n"
                 "ppu.cvt.rtte.satfinite.e5m2x2.f32 lo, %1, %2;\n"
                 "ppu.cvt.rtte.satfinite.e5m2x2.f32 hi, %3, %4;\n"
                 "ppu.mov.b32 %0, {lo, hi};\n"
                 "}"
                 : "=r"(packed) : "f"(x1), "f"(x0), "f"(x3), "f"(x2));
    return packed;
}

__device__ __forceinline__ float round_bf16(float value) {
    return float(bf16(value));
}

__device__ __forceinline__ uint32_t bf16_pair(float lo, float hi) {
    uint32_t result;
    asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
}

__device__ __forceinline__ float unpack_bf16(uint32_t pair, int half) {
    return __uint_as_float((pair << (half ? 0 : 16)) & 0xffff0000u);
}

}  // namespace sp_moe::isa
