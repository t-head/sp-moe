"""Accuracy, bit-exactness, ring-wrap, and CUDAGraph A/B tests for W8A8 SP-MoE with fused SE."""

from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_fp8_sp_moe import main


if __name__ == '__main__':
    main(shared=True)
