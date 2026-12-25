"""W4A4 routed and shared expert benchmarks for DSV4.1-Flash."""

from benchmarks import common
from tests import fp4_sp_moe_cases as cases


def main(*, shared_fp8_fp8_ptpc=False):
    common.main(cases=cases, quantization='mxfp4_k32_bf16_amax_div6_ue8m0',
                shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)
