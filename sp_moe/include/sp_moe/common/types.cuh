#pragma once

#include <hggc_bf16.h>
#include <hggc_runtime.h>
#include <cstdint>

namespace sp_moe {

using bf16 = __ppu_bfloat16;

// Include alignment and member offsets in host/device ABI checks.
struct LayoutHash {
    uint64_t hash = 14695981039346656037ull;

    constexpr void add(uint64_t word) {
        hash = (hash ^ word) * 1099511628211ull;
    }

    template <class T>
    constexpr void add_type() {
        add(sizeof(T));
        add(alignof(T));
    }
};

}  // namespace sp_moe
