"""Check W4A8 routed and fused PTPC shared expert readiness across workspace reuse."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import sp_moe_cases as cases
from tests.common import main
from tests.sp_moe_readiness import check_alternating


if __name__ == '__main__':
    main(cases=cases, shared_fp8_fp8_ptpc=True, check_alternating=check_alternating)
