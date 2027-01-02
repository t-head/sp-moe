"""SP MoE public API for Sail PPUs."""

from importlib import import_module


# Resolve only the requested precision so W4A8 and W4A4 can load independently.
_BACKENDS = {
    '.sp': (
        'SPSymmBuffer',
        'fp8_fp4_sp_moe',
        'get_symm_buffer_for_sp_moe',
        'transform_weights_for_sp_moe',
    ),
    '.fp4_sp': (
        'FP4SPSymmBuffer',
        'fp4_fp4_sp_moe',
        'get_symm_buffer_for_fp4_sp_moe',
        'transform_weights_for_fp4_sp_moe',
    ),
    '.fp8_sp': (
        'FP8SPSymmBuffer',
        'fp8_fp8_sp_moe',
        'get_symm_buffer_for_fp8_sp_moe',
        'transform_weights_for_fp8_sp_moe',
    ),
}
_EXPORTS = {name: backend for backend, names in _BACKENDS.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if f'.{name}' in _BACKENDS:
        return import_module(f'.{name}', __name__)
    backend = _EXPORTS.get(name)
    if backend is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(import_module(backend, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys() | {name[1:] for name in _BACKENDS})


__version__ = '0.2.3'
