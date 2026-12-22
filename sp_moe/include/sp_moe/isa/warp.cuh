#pragma once

#include <sp_moe/common/types.cuh>

namespace sp_moe::isa {

template <class T>
__device__ __forceinline__ auto first_lane(T value) {
    return __ppu_read_firstlane(value);
}

__device__ __forceinline__ void schedule_boundary() {
    __ppu_sched_bound();
}

}  // namespace sp_moe::isa
