#pragma once

#include <sp_moe/common/types.cuh>

namespace sp_moe::isa {

__device__ __forceinline__ uint32_t acquire(const uint32_t* address) {
    uint32_t result;
    asm volatile("ppu.ld.acquire.sys.global.b32 %0, [%1];"
                 : "=r"(result) : "l"(address) : "memory");
    return result;
}

__device__ __forceinline__ uint32_t acquire_device(const uint32_t* address) {
    uint32_t result;
    asm volatile("ppu.ld.acquire.gpu.b32 %0, [%1];"
                 : "=r"(result) : "l"(address) : "memory");
    return result;
}

__device__ __forceinline__ void release_device(uint32_t* address, uint32_t value) {
    asm volatile("ppu.st.release.gpu.b32 [%0], %1;"
                 :: "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ void release_system(uint32_t* address, uint32_t value) {
    asm volatile("ppu.st.release.sys.global.b32 [%0], %1;"
                 :: "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ uint32_t fetch_add_device(uint32_t* word, uint32_t count) {
    uint32_t old;
    asm volatile("ppu.atom.add.acq_rel.gpu.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(word), "r"(count) : "memory");
    return old;
}

__device__ __forceinline__ void pause() {
    asm volatile("ppu.nanosleep.u32 64;" ::: "memory");
}

__device__ __forceinline__ uint32_t unit_id() {
    uint32_t unit;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(unit));
    return unit;
}

// Bypass local caches for mailbox data shared across CEs or ranks.
template <class T>
__device__ __forceinline__ auto load_bypass(const T* address) {
    return __ldbl(address);
}

template <class T, class U>
__device__ __forceinline__ void store_bypass(T* address, U value) {
    __stbl(address, value);
}

__device__ __forceinline__ uint4 load_bulk(const uint4* src) {
    return __ppu_global_ldbl_bulk_b32x4(src);
}

__device__ __forceinline__ uint4 load_bulk_shared(const uint4* src) {
    return __ppu_shared_load_bulk_b32x4(src);
}

template <class T>
__device__ __forceinline__ T* uniform_shared_base(T* ptr) {
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    return reinterpret_cast<T*>(uint64_t(__ppu_read_firstlane(uint32_t(addr))) |
                                (uint64_t(__ppu_read_firstlane(uint32_t(addr >> 32))) << 32));
}

__device__ __forceinline__ uint4 load_bulk_shared_b32x4(const void* row_base, int lane) {
    return __ppu_shared_load_bulk_b32x4(reinterpret_cast<const uint4*>(uniform_shared_base(row_base)) + lane);
}

__device__ __forceinline__ uint2 load_bulk_shared_b32x2(const void* row_base, int lane) {
    return __ppu_shared_load_bulk_b32x2(reinterpret_cast<const uint2*>(uniform_shared_base(row_base)) + lane);
}

__device__ __forceinline__ void store_bulk_shared_b32x4(void* row_base, int lane, uint4 value) {
    __ppu_shared_store_bulk_b32x4(reinterpret_cast<uint4*>(uniform_shared_base(row_base)) + lane, value);
}

__device__ __forceinline__ uint4 load_bulk_remote(const uint4* src) {
    return __ppu_remote_load_bulk_b32x4(src);
}

__device__ __forceinline__ void store_bulk(uint4* dst, uint4 value) {
    __ppu_global_stbl_bulk_b32x4(dst, value);
}

__device__ __forceinline__ void store_bulk_b32x2(uint2* dst, uint2 value) {
    __ppu_global_stbl_bulk_b32x2(dst, value);
}

__device__ __forceinline__ void store_bulk_remote(uint4* dst, uint4 value) {
    __ppu_remote_store_bulk_ncp_b32x4(dst, value);
}

__device__ __forceinline__ void store_bulk_remote_b32x2(uint2* dst, uint2 value) {
    __ppu_remote_store_bulk_ncp_b32x2(dst, value);
}

__device__ __forceinline__ void wait_loads(int pending = 0) {
    __ppu_wait_vldcnt(pending);
}

__device__ __forceinline__ void wait_stores() {
    __ppu_wait_vstcnt(0);
}

__device__ __forceinline__ void wait_remote_stores() {
    __ppu_wait_remote_vstcnt(0);
}

__device__ __forceinline__ void sync_tsm() {
    __ppu_barrier_sync_nocnt(0, 1);
}

__device__ __forceinline__ void fence_system_uncached() {
    __ppu_threadfence_system_uncache();
}

}  // namespace sp_moe::isa
