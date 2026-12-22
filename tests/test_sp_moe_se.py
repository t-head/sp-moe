"""Check W4A8 routed and fused PTPC shared expert outputs against independent references."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import sp_moe_cases as cases
from tests.common import main


if __name__ == '__main__':
    main(cases=cases, shared_fp8_fp8_ptpc=True)
