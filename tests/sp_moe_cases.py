"""W4A8 DSV4.1-Flash cases, grouped reference and MegaMoE baseline."""

import torch
import triton
import triton.language as tl
from triton.language import core

from sp_moe import (
    fp8_fp4_sp_moe as decode,
    get_symm_buffer_for_sp_moe as allocate,
    transform_weights_for_sp_moe as transform,
)

from .common import SCALE_SPANS, GroupedReference

PRECISION = 'w4a8'
RUNNER = 'run.sh'
MEGA_OPTIONS = {'mma_type': 'fp8xfp4'}


def validate_world(parser, world):
    if world not in (8, 16, 32, 64):
        parser.error('W4A8 tests require EP8, EP16, EP32 or EP64')


def tile_boundaries(geometry, ranks):
    # One local token keeps rank 0 on the narrow grid. With all routes
    # targeting its first six experts, each receives exactly 47, 48 or 49 rows.
    if ranks == 16:
        yield True, [(1, rows - 1) + (0,) * (ranks - 2) for rows in (47, 48, 49)], {}

    # Cover the wide routed grids and the M48 transition on short queues.
    _, _, experts, topk = geometry

    def tokens(rows):
        return rows * (experts // ranks) // topk

    def uniform(points):
        return [(t,) * ranks for t in points]

    yield False, uniform(tokens(rows) + delta for rows in (32, 55, 64, 96, 128, 240, 256)
                         for delta in (0, 1) if tokens(rows) + delta != 192), {}

    # Vary the live expert rows independently of the outgoing token count.
    # Cover short projections and both sides of the two-slot split on M64 and M80.
    if ranks == 16:
        t_lo = min(max(tokens(48) - 1, 129), tokens(55))
        t_hi = tokens(55) + 1
        rows_limit = min(t_lo, t_hi)
        yield False, uniform((t_lo, t_hi)), {
            'expert_rows': tuple(
                tuple(min(r, rows_limit) for r in group)
                for group in ((16, 17, 48, 49, 64, 65), (80, 81, 96, 97, 128, 129))
            )
        }
        # Three and four M80 slots can hold a mix of M80 and M64 projections.
        t64 = tokens(64)
        if t64 >= 256:
            yield False, uniform((t64,)), {
                'expert_rows': ((160, 161, 192, 193, 208, 209), (224, 225, 240, 241, 255, 256))
            }
        else:
            m80_rows = ((128, 129, 144, 145, 160, 161), (162, 163, 166, 167, max(1, t64 - 1), t64))
            yield False, uniform((t64,)), {
                'expert_rows': tuple(tuple(min(r, t64) for r in group) for group in m80_rows)
            }
            yield False, uniform((256,)), {
                'expert_rows': ((160, 161, 192, 193, 208, 209), (224, 225, 240, 241, 255, 256))
            }

    # Check compact and full weights independently on each wide grid.
    formats = uniform(tokens(rows) + 1 for rows in (55, 64, 96, 128, 256))
    for spans in SCALE_SPANS:
        yield False, formats, {'scale_spans': spans}


def check_scale_bounds():
    """Exercise each projection independently without launching a decode."""
    hidden, inter = 1024, 128
    weights = [(torch.zeros((1, n, k // 2), dtype=torch.uint8),
                torch.full((1, n, k // 32), 122, dtype=torch.uint8))
               for n, k in ((2 * inter, hidden), (hidden, inter))]
    for layer, (_, scale) in enumerate(weights):
        for low, high, inverse in ((1, 27, 2. ** -113), (228, 254, 2. ** 114)):
            scale.fill_(low)
            scale[0, 0, 0] = high
            if transform(*weights)[layer][1] != inverse:
                raise AssertionError(f'W{layer + 1} incorrect inverse scale for [{low}, {high}]')
        for low, high in ((0, 3), (229, 255), (117, 144)):
            scale.fill_(low)
            scale[0, 0, 0] = high
            try:
                transform(*weights)
            except ValueError as error:
                if 'E8M0' not in str(error):
                    raise
            else:
                raise AssertionError(f'W{layer + 1} accepted E8M0 range [{low}, {high}]')
        scale.fill_(122)


def scale_layout_matches(pair, span):
    # Compact v2 weights are 2D (with versioned trailer); full v2 weights are 4D [E, N/128, K/64, 4352].
    return pair[0].ndim == (2 if span <= 3 else 4)


def _encode(values, scale):
    return (values * scale.reciprocal()).clamp(-448., 448.).to(torch.float8_e4m3fn), scale


def quantize(x):
    values = x.float()
    amax = values.abs().amax(dim=-1, keepdim=True).clamp_min(1.e-10)
    # MegaMoE pre_dispatch uses FP32 division. A scalar divisor gets
    # folded into a reciprocal multiply by this torch backend.
    return _encode(values, amax / torch.full_like(amax, 448.))


@triton.jit
def _w1_fp32(X, W, Out, M, N: tl.constexpr, K: tl.constexpr):
    # The FP8 MMA accumulates differently from a BF16 dot of the same values.
    # The per-rank weight tensor can span more than 2**31 elements.
    expert = tl.program_id(2).to(tl.int64)
    rows = expert * M + tl.program_id(1) * 16 + tl.arange(0, 16)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    acc = tl.full((16, 64), 0., tl.float32)
    for block in range(K // 32):
        k = block * 32 + tl.arange(0, 32)
        x = tl.load(X + rows[:, None] * K + k[None, :])
        w = tl.load(W + (expert * N + cols[:, None]) * K + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc)


@core.extern
def _rcp(x, _semantic=None):
    return core.extern_elementwise(
        "", "", [x], {(tl.float32,): ("llvm.ppu.rcp.f32", tl.float32)},
        is_pure=True, _semantic=_semantic)


@triton.jit
def _quantize(X, Out, SF, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, col < N, other=0.).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), 0), 1.e-10)
    scale = amax * _rcp(tl.full((), 448., tl.float32))
    tl.store(SF + row, scale)
    tl.store(Out + row * N + col, (x * _rcp(scale)).to(tl.float8e4nv), col < N)


def _decode_mxfp4(packed, scales):
    # Preserve both E2M1 signs of zero and apply each K32 power of two exactly.
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.bfloat16, device=packed.device)
    lut = torch.cat((lut, -lut))
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    values = lut[codes.int()].unflatten(-1, (-1, 32))
    return (values * (scales.short() << 7).view(torch.bfloat16).unsqueeze(-1)).flatten(-2)


class ReferenceMoE(GroupedReference):
    unit_scale = 1

    def __init__(self, deep_gemm, w1, w1_sf, w2, w2_sf, rank, ranks):
        # Rebase the original MXFP4 scales into the normal E5M2 range before W1.
        low, high = torch.aminmax(w1_sf)
        shift = max(114 - int(low), min(0, 140 - int(high)))
        super().__init__(rank, ranks)
        self.w1 = _decode_mxfp4(w1, (w1_sf.short() + shift).byte()).to(torch.float8_e5m2)
        self.inverse = 2.0 ** -shift
        self.gemm = deep_gemm.m_grouped_gemm_fp8_fp4_bf16_nt_masked
        mode = deep_gemm.PreprocessMode.W4A8_MXFP4_MMA
        self.w2 = deep_gemm.preprocess_weights_and_scales(mode, False, w2, w2_sf)

    def _project(self, x, sf, weight, out, counts, m):
        self.gemm((x.view(torch.float8_e4m3fn), sf), weight[:2], out, counts, m, inv_scale=weight[2])

    def _gate_up(self, x, sf):
        experts, m, k = x.shape
        n = self.w1.size(1)
        out = torch.empty((experts, m, n), dtype=torch.float32, device=x.device)
        _w1_fp32[(n // 64, m // 16, experts)](
            x.view(torch.float8_e4m3fn), self.w1, out, m, n, k, num_warps=1)
        return out.mul_(sf * self.inverse)

    def quantize_mid(self, activation):
        rows, n = activation.shape
        out = torch.empty_like(activation, dtype=torch.float8_e4m3fn)
        scale = activation.new_empty((rows, 1))
        _quantize[(rows,)](activation, out, scale, n, triton.next_power_of_2(n))
        return out, scale


def activation_matches(mega, packed, scales):
    return (torch.equal(mega.x[:len(packed)].view(torch.uint8), packed.view(torch.uint8)) and
            torch.equal(mega.x_sf[:len(packed)], scales))


def mega_transform(deep_gemm):
    return deep_gemm.transform_weights_for_w4a8_mega_moe


def mega_decode(deep_gemm):
    return deep_gemm.fp8_fp4_mega_moe
