"""Sail compiler identity and persistent cache for JIT-compiled kernels."""

import fcntl
from functools import cache
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from threading import Lock


_INCLUDE = Path(__file__).resolve().parents[1] / 'include'
_FLAGS = (
    '-std=c++17', '-arch=ppu_15', '-dopt', '3', '-O3', '-lineinfo', '-Xcompiler=-fPIC', '-shared',
    # Inline the synchronization and shuffle stubs in persistent kernels.
    '-Xllvm=-force-remove-attribute=__ppukernel_syncthreads_void:noinline',
    '-Xllvm=-force-remove-attribute=__ppukernel_syncwarp_void:noinline',
    '-Xllvm=-force-remove-attribute=__ppukernel_ballot_sync_u32:noinline',
    '-Xllvm=-force-remove-attribute=__ppukernel_any_sync_i32:noinline',
    '-Xllvm=-force-remove-attribute=__ppukernelstub_shuffle_idx_sync_pred:noinline',
    '-Xllvm=-force-remove-attribute=__ppukernelstub_shuffle_bfly_sync_pred:noinline',
    '-Xllvm=-force-remove-attribute=__ppukernelstub_shuffle_up_sync_pred:noinline',
    '-Xllvm=-force-remove-attribute=__ppukernelstub_shuffle_down_sync_pred:noinline',
)


_INCLUDE_LINE = re.compile(rb'^[ \t]*(#[ \t]*include\b[^\r\n]*)', re.MULTILINE)
_HEADER_HASHES: dict[Path, bytes] = {}
_INIT_LOCK = Lock()


@cache
def _compiler():
    sdk = Path(os.environ.get('PPU_SDK') or os.environ.get('PPU_HOME') or '/usr/local/PPU_SDK')
    default = sdk / 'bin/hgcc'
    compiler = shutil.which(os.environ.get('SP_MOE_HGCC') or (str(default) if default.is_file() else 'hgcc'))
    if not compiler:
        raise RuntimeError('Activate the Sail SDK or set PPU_SDK or SP_MOE_HGCC.')
    output = subprocess.check_output([compiler, '--version'], text=True, stderr=subprocess.STDOUT)
    version = re.search(r'\b(?:release|version)\s+(\d+\.\d+(?:\.\d+)?)', output, re.IGNORECASE)
    if not version:
        raise RuntimeError(f'Cannot determine the hgcc version from {compiler}')
    return Path(compiler).absolute(), version[1]


def _hash_code(code: bytes, stack: tuple[Path, ...]) -> bytes:
    digest = sha256()
    for line in _INCLUDE_LINE.findall(code):
        include = re.match(rb'#include <([^<>\s"]+)>', line)
        if not include:
            raise ValueError(f'Non-standard include in {stack[-1]}: {os.fsdecode(line)}')
        if not include[1].startswith(b'sp_moe/'):
            continue
        path = _INCLUDE / os.fsdecode(include[1])
        if path in stack:
            raise ValueError(f'Circular include in {stack[-1]}: {path}')
        if path not in _HEADER_HASHES:
            _HEADER_HASHES[path] = _hash_code(path.read_bytes(), (*stack, path))
        digest.update(_HEADER_HASHES[path])
    digest.update(sha256(code).digest())
    return digest.digest()


@cache
def _source_hash(source: str) -> str:
    return _hash_code(source.encode(), (Path('kernel.cu'),)).hex()


def compile_kernel(entry: str, source: str, defines: tuple[str, ...], cache: Path) -> Path:
    """Publish a complete source and library pair for each specialization."""
    flags = _FLAGS + (('-Xllvm=-ppu-pref-mma-reuse=true', '-Xllvm=-ppu-simt-branch=false')
                      if entry in ('fp4_fp4_sp_moe', 'fp8_fp4_sp_moe') else ())
    # Compiler identity and internal headers stay fixed for this process.
    with _INIT_LOCK:
        compiler, version = _compiler()
        signature = (entry, version, flags, defines, _source_hash(source))
    key = sha256(repr(signature).encode()).hexdigest()
    target = cache / f'kernel.{entry}.{key}'
    library = target / 'kernel.so'
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / f'{target.name}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=cache) as folder:
                    tmp = Path(folder)
                    (tmp / 'kernel.cu').write_text(source, encoding='utf-8')
                    subprocess.run([compiler, *flags, f'-I{_INCLUDE}', *defines,
                                    '-o', 'kernel.so', 'kernel.cu'], cwd=tmp, check=True)
                    # Flush the files and then their directory entries before publishing to other ranks.
                    for path in (tmp / 'kernel.cu', tmp / 'kernel.so', tmp):
                        fd = os.open(path, os.O_RDONLY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                    tmp.rename(target)
    if not library.is_file() or not (target / 'kernel.cu').is_file():
        raise RuntimeError(f'Incomplete JIT cache entry. Remove {target} and retry.')
    return library
