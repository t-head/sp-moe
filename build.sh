#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
# Build the host extension and package the sources used by hgcc at runtime.
rm -rf build dist sp_moe.egg-info
python setup.py build_ext --inplace bdist_wheel
