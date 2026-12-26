"""Specialize and load the W4A4 SP MoE kernel."""

import ctypes as ct
from functools import cache

from ...layout.fp4_sp_moe import LOCAL_RANKS
from ...runtime.jit import compile_kernel


_ENTRY = 'fp4_fp4_sp_moe'


class Kernel:
    """A loaded library owns code only. Each workspace owns its arguments and streams."""

    def __init__(self, path, multi_node):
        self.library = ct.CDLL(str(path))

        def bind(name, *args, result=ct.c_int):
            fn = self.library[name]
            fn.argtypes = args
            fn.restype = result
            return fn

        self.abi = bind('sp_moe_launch_abi', result=ct.c_uint64)()
        self.header_bytes = bind('sp_moe_header_bytes')()
        self.configure = ct.cast(self.library['sp_moe_configure_partition'], ct.c_void_p).value
        self.decode = ct.cast(self.library[_ENTRY], ct.c_void_p).value
        self.init_silu = bind('sp_moe_init_silu', ct.c_void_p, ct.c_void_p)
        if multi_node:
            self.probe_peers = bind('sp_moe_probe_peers', ct.c_void_p, ct.c_int, ct.c_void_p)


# Keep the loaded kernel alive while captured graphs can reference its entry points.
@cache
def _load_kernel(defines, cache_dir, multi_node):
    source = f'#include <sp_moe/impls/{_ENTRY}.cuh>' + _SETUP_HOOKS
    path = compile_kernel(_ENTRY, source, defines, cache_dir)
    return Kernel(path, multi_node)


def prepare_kernel(layout, intermediate, dispatch_ces, cache_dir, deep_pipeline, split_m96):
    defines = (
        f'-DSP_MOE_HIDDEN={layout.hidden}',
        f'-DSP_MOE_INTERMEDIATE={intermediate}',
        f'-DSP_MOE_EXPERTS={layout.experts}',
        f'-DSP_MOE_TOPK={layout.topk}',
        f'-DSP_MOE_RANKS={layout.ranks}',
        f'-DSP_MOE_MAX_RANKS={max(LOCAL_RANKS, layout.ranks)}',
        f'-DSP_MOE_DISPATCH_CES={dispatch_ces}',
        f'-DSP_MOE_DEEP_PIPELINE={int(deep_pipeline)}',
        f'-DSP_MOE_SPLIT_M96={int(split_m96)}',
    )
    return _load_kernel(defines, cache_dir, layout.ranks > LOCAL_RANKS)


# Compile setup hooks in the same translation unit as the selected launch layout.
_SETUP_HOOKS = '''

#if SP_MOE_MAX_RANKS > 8
extern "C" int sp_moe_probe_peers(uint8_t* const* peers, int rank, hggcStream_t stream) {
    sp_moe::comm::probe_peer_stores<sp_moe::MaxRanks><<<1, 64, 0, stream>>>(peers, rank);
    return hggcGetLastError();
}
#endif

extern "C" uint64_t sp_moe_launch_abi() {
    constexpr auto fingerprint = sp_moe::Launch::abi();
    return fingerprint;
}

extern "C" int sp_moe_header_bytes() {
    return int(sizeof(sp_moe::Header));
}

extern "C" int sp_moe_init_silu(float* table, hggcStream_t stream) {
    sp_moe::make_silu_table<<<256, 256, 0, stream>>>(table);
    return hggcGetLastError();
}
'''
