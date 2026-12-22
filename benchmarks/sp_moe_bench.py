"""W4A8 routed and shared expert benchmarks for DSV4.1-Flash."""

from benchmarks import common
from tests import sp_moe_cases as cases


def _scale_view(scales, tokens):
    return scales[:tokens]


def main(*, shared_fp8_fp8_ptpc=False):
    common.main(cases=cases, scale_view=_scale_view, quantization='fp8_e4m3_per_token',
                shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc, supports_pre_dispatch=True)
