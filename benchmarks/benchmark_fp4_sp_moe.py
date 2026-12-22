"""Benchmark W4A4 SP MoE against W4A4 MegaMoE."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.fp4_sp_moe_bench import main


if __name__ == '__main__':
    main()
