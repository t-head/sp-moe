"""W4A4 routed and shared expert benchmarks for DSV4.1-Flash."""

import torch

from benchmarks import common
from tests import fp4_sp_moe_cases as cases


def _scale_view(scales, tokens):
    # MegaMoE packs each pair of K32 scales into one uint16.
    return scales[0, 0, :tokens].view(torch.uint8)


def main(*, shared_fp8_fp8_ptpc=False):
    common.main(cases=cases, scale_view=_scale_view, quantization='mxfp4_k32_bf16_amax_div6_ue8m0',
                shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)
