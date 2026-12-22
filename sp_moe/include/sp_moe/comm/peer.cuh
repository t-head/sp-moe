#pragma once

#include <sp_moe/isa/memory.cuh>

namespace sp_moe::comm {

// Remote transfers use ICN. Producer warps drain and fence their writes
// before the joined finalize kernel publishes the output epoch.
__device__ __forceinline__ uint4 load_peer(const uint4* src, bool local) {
    if (!local) return isa::load_bulk_remote(src);
    return isa::load_bulk(src);
}

__device__ __forceinline__ void store_peer(uint4* dst, uint4 payload, bool local) {
    if (local) isa::store_bulk(dst, payload);
    else isa::store_bulk_remote(dst, payload);
}

__device__ __forceinline__ void publish_epoch(uint32_t* notice, uint32_t epoch) {
    isa::release_system(notice, epoch);
}

template <int Peers>
__global__ void probe_peer_stores(uint8_t* const* peers, int rank) {
    const int peer = threadIdx.x;
    if (peer < Peers) {
        const unsigned value = rank + 1;
        isa::store_bypass(reinterpret_cast<uint4*>(peers[peer]) + rank, uint4{value, value, value, value});
        isa::fence_system_uncached();
    }
}

}  // namespace sp_moe::comm
