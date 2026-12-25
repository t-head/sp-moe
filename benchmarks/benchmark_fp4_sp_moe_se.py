"""Benchmark W4A4 fused SE against MegaMoE and PTPC SE on parallel streams."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.fp4_sp_moe_bench import main


if __name__ == '__main__':
    main(shared_fp8_fp8_ptpc=True)
