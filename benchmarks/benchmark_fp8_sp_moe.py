"""Benchmark W8A8 SP MoE (routed-only) against W8A8 MegaMoE."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.fp8_sp_moe_bench import main


if __name__ == '__main__':
    main(shared=False)
