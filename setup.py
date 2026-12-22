"""Build SP MoE's PyTorch extension and ship the device headers for hgcc."""
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess

from setuptools import find_namespace_packages, setup
from setuptools.command.build_py import build_py
from torch.utils.cpp_extension import BuildExtension, CppExtension


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / 'sp_moe'


class BuildPy(build_py):
    def get_source_files(self):
        # Feed egg_info and sdist the same sources without installing them in the wheel.
        patterns = ('tests/*.py', 'benchmarks/*.py', 'scripts/*.sh', 'assets/*.png')
        extras = [str(path.relative_to(ROOT)) for pattern in patterns for path in ROOT.glob(pattern)]
        return super().get_source_files() + ['build.sh', 'requirements.txt', 'docs/README.md'] + extras


def find_sdk():
    sdk = Path(os.environ.get('PPU_SDK') or os.environ.get('PPU_HOME') or '/usr/local/PPU_SDK')
    default = sdk / 'bin/hgcc'
    compiler = shutil.which(os.environ.get('SP_MOE_HGCC') or (str(default) if default.is_file() else 'hgcc'))
    if not compiler:
        raise RuntimeError('Activate the Sail SDK or set PPU_SDK or SP_MOE_HGCC.')
    if not default.is_file() or os.environ.get('SP_MOE_HGCC'):
        sdk = Path(compiler).resolve().parents[1]
    return sdk.resolve(), compiler


def sdk_version(compiler):
    macros = '__HGGCCC_VER_MAJOR__ __HGGCCC_VER_MINOR__ __HGGCCC_VER_BUILD__'
    output = subprocess.check_output(
        [compiler, '-E', '-x', 'cu', '/dev/stdin', '-o', '/dev/stdout'],
        input=f'SP_MOE_VERSION {macros}\n', text=True, timeout=15,
    )
    match = re.search(r'SP_MOE_VERSION\s+(\d+)\s+(\d+)\s+(\d+)', output)
    if not match:
        raise RuntimeError(f'Cannot determine the Sail SDK version from {compiler}')
    return '.'.join(match.groups())


def get_package_version(compiler):
    source = (PACKAGE / '__init__.py').read_text(encoding='utf-8')
    match = re.search(r"^__version__\s*=\s*(.*)$", source, re.MULTILINE)
    if match is None:
        raise RuntimeError('sp_moe/__init__.py must define __version__')
    version = ast.literal_eval(match.group(1))
    if os.environ.get('SP_MOE_USE_LOCAL_VERSION', '1') == '0':
        return version

    revision = 'local'
    if (ROOT / '.git').exists():
        def git(*args):
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()

        try:
            commit = git('rev-parse', '--short=8', 'HEAD')
            dirty = bool(git('status', '--porcelain'))
        except (OSError, subprocess.CalledProcessError):
            pass  # A source tree may include .git without a usable Git checkout.
        else:
            revision = f'g{commit}' + ('.dirty' if dirty else '')
    return f'{version}+sdk{sdk_version(compiler)}.{revision}'


def extension(sdk):
    includes = [PACKAGE / 'include', sdk / 'targets/x86_64-linux/include',
                sdk / 'include', sdk / 'include/cccl']
    headers = [*ROOT.glob('csrc/apis/*.hpp'), PACKAGE / 'include/sp_moe/common/types.cuh',
               *PACKAGE.glob('include/sp_moe/layout/*.cuh')]
    return CppExtension(
        name='sp_moe._C',
        sources=['csrc/python_api.cpp'],
        include_dirs=[str(path) for path in includes if path.is_dir()],
        depends=sorted(str(p.relative_to(ROOT)) for p in headers),
        extra_compile_args={'cxx': ['-O3', '-std=c++17', '-g0', '-fvisibility=hidden']},
    )


if __name__ == '__main__':
    sdk, compiler = find_sdk()
    setup(
        name='sp_moe',
        version=get_package_version(compiler),
        description=(
            'SP MoE accelerates mixture-of-experts inference with low-precision decode '
            'and real-time load balance for Sail PPUs.'
        ),
        long_description=(ROOT / 'README.md').read_text(encoding='utf-8'),
        long_description_content_type='text/markdown',
        packages=find_namespace_packages(
            include=['sp_moe', 'sp_moe.*'],
            exclude=['sp_moe.include', 'sp_moe.include.*', '*.__pycache__', '*.__pycache__.*'],
        ),
        package_data={'sp_moe': ['include/sp_moe/**/*.cuh', 'include/sp_moe/**/*.hpp']},
        ext_modules=[extension(sdk)],
        cmdclass={'build_ext': BuildExtension, 'build_py': BuildPy},
        python_requires='>=3.10',
        zip_safe=False,
    )
