"""W4A8 routed and shared expert benchmarks for DSV4.1-Flash."""

from benchmarks import common
from tests import sp_moe_cases as cases


def main(*, shared_fp8_fp8_ptpc=False):
    common.main(cases=cases, quantization='fp8_e4m3_per_token',
                shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)
