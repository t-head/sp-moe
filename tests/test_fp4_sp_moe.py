"""Test W4A4 routed expert accuracy against grouped GEMM."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import fp4_sp_moe_cases as cases
from tests.common import main


if __name__ == '__main__':
    main(cases=cases)
