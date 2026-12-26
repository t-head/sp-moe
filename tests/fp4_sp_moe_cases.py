"""W4A4 DSV4.1-Flash cases, grouped reference and MegaMoE baseline."""

import torch
import triton
import triton.language as tl

from sp_moe import (
    fp4_fp4_sp_moe as decode,
    get_symm_buffer_for_fp4_sp_moe as allocate,
    transform_weights_for_fp4_sp_moe as transform,
)

from .common import GroupedReference, _pack_fp4_rne

PRECISION = 'w4a4'
RUNNER = 'run_fp4.sh'
MEGA_OPTIONS = {}


def validate_world(parser, world):
    if world < 1:
        parser.error('SP MoE tests require torchrun')


def tile_boundaries(geometry, ranks, shared):
    hidden, intermediate, experts, topk = geometry
    local = experts // ranks
    if ranks not in (8, 16, 32, 64) or local > 64:
        return

    if local == topk or ranks == 8:
        # Reproduce the six-expert EP64 schedule in single-node CI. With one
        # dispatch CE, the mixed batches straddle both ends of the M192 window.
        vectors = [(119, 120) * (ranks // 2), (152, 153) * (ranks // 2)]
        if local != topk:
            vectors.append((128,) * ranks)
        if shared:
            # Exercise adjacent partial batches with the same eight pull groups.
            vectors.append((123, 124) * (ranks // 2))
        else:
            # Straddle M144 with adjacent outgoing batch sizes.
            vectors.append((144, 145) * (ranks // 2))
        compact_geometry = (hidden, intermediate, topk * ranks, topk)
        yield False, vectors, {'geometry': compact_geometry}
        # Only experts with 129 to 144 rows use M144, even at 152 tokens.
        # Exercise both load warps with compact scales and inline scales on either layer.
        rows144 = ((127, 128, 129, 143, 144, 144), (128, 129, 130, 142, 143, 144))
        rows152 = ((127, 128, 129, 143, 144, 145), (128, 129, 144, 145, 151, 152))
        if not shared:
            yield False, [(144,) * ranks], {'geometry': compact_geometry, 'expert_rows': rows144}
        yield False, [(152,) * ranks], {'geometry': compact_geometry, 'expert_rows': rows152}
        for spans in ((3, 3), (3, 4), (4, 3)):
            yield False, [(152 if shared else 144,) * ranks], {
                'geometry': compact_geometry, 'expert_rows': rows152 if shared else rows144,
                'scale_spans': spans,
            }

    # Keep adjacent grids in one workspace, including mixed grids across ranks.
    if shared:
        vectors = []
        for rows in (128, 192, 256):
            last = rows * local // topk
            # Straddle 192 without adding it back to the per-rank token sweep.
            lower = 191 if last == 192 else last
            vectors.extend([(lower,) * ranks, (last + 1,) * ranks, (lower, last + 1) * (ranks // 2)])
            if rows == 128:
                vectors.extend([(last,) + (1,) * (ranks - 1), (1,) + (last,) * (ranks - 1)])
        # Exercise three shared tiles with the routed M128 schedule in both directions.
        first = max(257, 80 * local // topk + 1)
        if first <= min(3 * 128, 128 * local // topk):
            vectors.extend([(first,) + (1,) * (ranks - 1), (1,) + (first,) * (ranks - 1)])
        yield False, vectors, {}

        # Use 14 routed experts per rank to cross the M96 cutoff before
        # the shared projection switches from M192 to M256.
        if ranks in (8, 16):
            last = 80 * 14 // topk
            vectors = [(n,) * ranks for n in (last, last + 1, 191, 193, 248, 255, 256, 257)]
            vectors.append((191, 256) * (ranks // 2))
            for n in (248, 255, 256):
                vectors.extend([(n,) + (1,) * (ranks - 1), (1,) + (n,) * (ranks - 1)])
            yield False, vectors, {'geometry': (hidden, intermediate, 14 * ranks, topk)}

    # Exercise M64 and M96 projections and a second slot. Only the
    # routed-only schedule splits W2 columns for these projections.
    if 8 < local <= 32:
        tokens = 64 * local // topk
        if tokens >= 97:
            yield False, [(tokens,) * ranks], {
                'expert_rows': ((1, 63, 64, 65, 95, 96), (63, 64, 65, 95, 96, 97)),
            }

        # Exercise the tall W1 slot and both W2 row ranges, including a tail
        # in the next slot. Also switch between paired and single gate tickets.
        boundary = 127 * local // topk + 1
        for counts in (
            ((63, 64, 65, 127, 128, 129), (159, 160, 161, 191, 192, 193)),
            ((1, 15, 31, 32, 33, 64), (1, 15, 31, 32, 33, 65)),
        ):
            yield False, [(boundary,) * ranks], {'expert_rows': counts}

    # Force both sides of the M128 split independently of the local token estimate.
    tokens = max(193, 80 * local // topk + 1)
    if local <= 8 or tokens * topk <= 128 * local:
        for counts in (
            ((95, 96, 97, 127, 128, 129), (1, 32, 33, 191, 192, 193)),
            ((63, 64, 65, 159, 160, 161), (129, 130, 159, 160, 161, 162)),
        ):
            yield False, [(tokens,) * ranks], {'expert_rows': counts}


def scale_layout_matches(pair, span):
    # Compact packets carry int32 origins. Full packets expose inline UE8M0 bytes.
    return pair[1].dtype == (torch.int32 if span <= 3 else torch.uint8)


def quantize(x):
    """Match the K32 BF16 input conversion used by Sail MegaMoE pre_dispatch."""
    groups = x.unflatten(-1, (-1, 32))
    # Both the reciprocal of six and the product are rounded to BF16 before
    # rounding up to the UE8M0 scale. The E2M1 conversion uses nearest-even.
    sf = groups.abs().amax(-1) * x.new_tensor(1.0 / 6.0)
    exponent = (sf.view(torch.int16).int() + 127) >> 7
    inverse = ((254 - exponent) << 23).view(torch.float32)
    values = groups.float() * inverse.unsqueeze(-1)
    return _pack_fp4_rne(values, groups.view(torch.int16) < 0), exponent.to(torch.uint8)


@triton.jit
def _w1_fp32(X, XS, W, WS, Out, M, N: tl.constexpr, K: tl.constexpr):
    # Match MXFP4 K64 accumulation before SwiGLU. BF16 dot products round differently.
    # Packed W1 exceeds 2 GiB on EP1 and EP2. Widen before multiplying the expert stride.
    expert = tl.program_id(2).to(tl.int64)
    rows = expert * M + tl.program_id(1) * 16 + tl.arange(0, 16)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    acc = tl.full((16, 64), 0., tl.float32)
    for block in range(K // 64):
        k = block * 32 + tl.arange(0, 32)
        s = block * 2 + tl.arange(0, 2)
        x = tl.load(X + rows[:, None] * (K // 2) + k[None, :])
        xs = tl.load(XS + rows[:, None] * (K // 32) + s[None, :])
        w = tl.load(W + (expert * N + cols[:, None]) * (K // 2) + k[None, :])
        ws = tl.load(WS + (expert * N + cols[:, None]) * (K // 32) + s[None, :])
        acc = tl.dot_scaled(x, xs, 'e2m1', tl.trans(w), ws, 'e2m1', acc)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc)


class ReferenceMoE(GroupedReference):
    unit_scale = 127

    def __init__(self, deep_gemm, w1, w1_sf, w2, w2_sf, rank, ranks):
        super().__init__(rank, ranks)
        self.w1 = w1, w1_sf
        self.gemm = deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked
        self.w2 = w2, deep_gemm.preprocess_mxfp4_scales(w2_sf)

    def _project(self, x, sf, weight, out, counts, m):
        self.gemm((x, sf), weight, None, out, counts, m)

    def _gate_up(self, x, sf):
        experts, m, packed_k = x.shape
        n = self.w1[0].size(1)
        out = torch.empty((experts, m, n), dtype=torch.float32, device=x.device)
        _w1_fp32[(n // 64, m // 16, experts)](x, sf, *self.w1, out, m, n, 2 * packed_k, num_warps=1)
        return out

    def quantize_mid(self, activation):
        groups = activation.unflatten(-1, (-1, 32))
        amax = groups.abs().amax(dim=-1).clamp_min(1.e-10)
        mantissa, exponent = torch.frexp(amax)
        # frexp returns a mantissa in [0.5, 1). The K32 scale covers amax / 6.
        scale_exp = exponent - 3 + (mantissa > .75)
        values = torch.ldexp(groups, -scale_exp.unsqueeze(-1))
        return _pack_fp4_rne(values, values.signbit()), (scale_exp + 127).to(torch.uint8)


def activation_matches(mega, packed, scales):
    # MegaMoE stores two local K32 scale bytes per uint16 word.
    return (torch.equal(mega.x[:len(packed)], packed) and
            torch.equal(mega.x_sf[0, 0, :len(packed)].view(torch.uint8), scales))


def mega_transform(deep_gemm):
    return deep_gemm.transform_weights_for_mega_moe


def mega_decode(deep_gemm):
    return deep_gemm.fp4_fp4_mega_moe
