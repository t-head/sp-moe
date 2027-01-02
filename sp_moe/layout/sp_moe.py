"""W4A8 activation views and weight packing."""

from dataclasses import dataclass
from functools import cached_property
from math import prod

import torch


LOCAL_RANKS, MAX_RANKS = 8, 64
MAX_RETURN_SLOTS = 1 << 26
HEADER_BYTES = 256
W4A8_PACKED_MAGIC = 0x57344138
W4A8_PACKED_VERSION = 2
W4A8_COMPACT_TRAILER_BYTES = 128


def align(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


@dataclass(frozen=True)
class BufferView:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass(frozen=True)
class SPBufferLayout:
    ranks: int
    experts: int
    capacity: int
    topk: int
    hidden: int

    @property
    def local_experts(self) -> int:
        return self.experts // self.ranks

    @property
    def max_routes(self) -> int:
        return self.capacity * self.ranks * self.topk

    @property
    def header_bytes(self):
        peers = max(LOCAL_RANKS, self.ranks)
        return align(4 * peers * 4, HEADER_BYTES)

    @cached_property
    def views(self) -> tuple[BufferView, ...]:
        capacity, topk, hidden = self.capacity, self.topk, self.hidden
        words = 2 * self.local_experts + capacity * topk
        specs = (
            ('x', (capacity, hidden), torch.float8_e4m3fn, 1),
            ('x_sf', (capacity, 1), torch.float32, 4),
            ('topk_idx', (capacity, topk), torch.int64, 8),
            ('topk_weights', (capacity, topk), torch.float32, 4),
            ('_returns', (capacity, topk, hidden), torch.bfloat16, 2),
            ('_routes', (2, self.ranks, words), torch.int32, 4),
        )
        offset = self.header_bytes
        views = []
        for name, shape, dtype, itemsize in specs:
            offset = align(offset, HEADER_BYTES)
            nbytes = prod(shape) * itemsize
            views.append(BufferView(name, shape, dtype, offset, nbytes))
            offset += nbytes
        return tuple(views)

    @property
    def nbytes(self) -> int:
        last = self.views[-1]
        return last.offset + last.nbytes


def _check_tensor(tensor, shape, dtype, device):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype
            or tensor.device != device or not tensor.is_contiguous()):
        raise ValueError(f'expected contiguous {dtype} {shape} on {device}')
    if tensor.is_neg():
        raise ValueError('SP MoE does not support negative views')
    return tensor


def check_weight_dimensions(hidden: int, intermediate: int) -> None:
    if not (1024 <= hidden <= 8192 and hidden % 512 == 0
            and intermediate >= 128 and intermediate % 128 == 0):
        raise ValueError('expected hidden in [1024, 8192] aligned to 512 and a positive intermediate aligned to 128')


def _pack_matrix(weight, n, k_tiles, fragment_bytes, first, *, as_mma_a=False):
    leading = weight.shape[:-2]
    # K tile, warp lane and four packed registers in instruction order.
    packed = weight.view(torch.uint8).reshape(-1, n // 16, 2, 8, k_tiles, 2, 4, fragment_bytes // 128)
    # A fragments visit both rows before advancing K. B visits both K halves first.
    order = (5, 2) if as_mma_a else (2, 5)
    packed = packed.permute(0, 1, 4, 3, 6, *order, 7).contiguous()
    # A packed W1 N128 stripe pairs 64 gate channels with their 64 up
    # channels. A W2 stripe holds 128 consecutive output channels.
    if first:
        packed = packed.view(-1, 2, n // 64, 2, k_tiles, fragment_bytes).permute(0, 2, 4, 1, 3, 5)
    else:
        packed = packed.view(-1, n // 64, 4, k_tiles, fragment_bytes).permute(0, 1, 3, 2, 4)
    packed = packed.contiguous().view(*leading, n // 16, k_tiles, fragment_bytes)
    return packed


def _pack_scales(scale, n, k_tiles, scale_bytes, first):
    leading = scale.shape[:-2]
    # One vector per lane group carries the exponents of all four panels.
    if first:
        scale = scale.reshape(-1, 2, n // 64, 2, 2, 8, k_tiles, scale_bytes)
        scale = scale.permute(0, 2, 6, 5, 1, 3, 4, 7)
    else:
        scale = scale.reshape(-1, n // 64, 4, 2, 8, k_tiles, scale_bytes)
        scale = scale.permute(0, 1, 5, 4, 2, 3, 6)
    scale = scale.contiguous().view(*leading, n // 16, k_tiles, 16 * scale_bytes)
    return scale


def _packet(tensor, n, k_tiles, slice_bytes, *, slices=2):
    """Each AIU transfer covers two N64 groups at the same K position."""
    leading = tensor.shape[:-3]
    pairs = n // 128
    grouped = tensor.view(-1, pairs, 2, k_tiles // slices, slices, slice_bytes)
    return grouped.permute(0, 1, 3, 2, 4, 5).reshape(*leading, pairs, k_tiles // slices, 2 * slices * slice_bytes)


def _check_routed(pair, n, k):
    weight, scale = pair
    shape = (*weight.shape[:-2], n)
    _check_tensor(weight, (*shape, k // 2), torch.uint8, weight.device)
    _check_tensor(scale, (*shape, k // 32), torch.uint8, weight.device)
    return weight, scale


def _pack_shared(pair, n, k, *, first):
    weight, scale = pair
    _check_tensor(weight, (n, k), torch.float8_e4m3fn, weight.device)
    _check_tensor(scale, (n, 1), torch.float32, weight.device)
    k_tiles = k // 32
    packed = _pack_matrix(weight, n, k_tiles, 512, first)
    return _packet(packed, n, k_tiles, 2048), scale


def _pack_routed(pair, n, k, *, first):
    weight, scale = _check_routed(pair, n, k)
    experts = weight.shape[0]
    k_tiles = k // 64
    low, high = (int(v.item()) for v in torch.aminmax(scale))
    if low == 0 or high == 255 or high - low > 26:
        raise ValueError('W4A8 requires finite E8M0 exponents with a spread of at most 26')
    shift = 114 - low if low < 114 else min(0, 140 - high)
    inverse_scale = 2.0 ** -shift
    # Rebase E8M0 scales into s in [0, 26] for lossless VALU prmt.b32 E5M2 expansion.
    s = (scale.to(torch.int16) + shift - 114).to(torch.uint8)
    # W1 interleaves [gate0, up0, gate1, up1] (16 cols each) per N64 stripe so each
    # WarpN=32 warp owns one matching (gate, up) pair of 16 channels; W2 keeps 64 consecutive channels.
    if first:
        w = weight.view(experts, 2, n // 64, 2, 16, k_tiles, 32)
        w = w.permute(0, 2, 5, 3, 1, 4, 6).reshape(experts, n // 64, k_tiles, 4, 16, 32)
        sc = s.view(experts, 2, n // 64, 2, 16, k_tiles, 2)
        sc = sc.permute(0, 2, 5, 3, 1, 4, 6).reshape(experts, n // 64, k_tiles, 4, 16, 2)
    else:
        w = weight.view(experts, n // 64, 4, 16, k_tiles, 32).permute(0, 1, 4, 2, 3, 5).contiguous()
        sc = s.view(experts, n // 64, 4, 16, k_tiles, 2).permute(0, 1, 4, 2, 3, 5).contiguous()

    # Pack 8 E2M1 nibbles per (panel, lane, k_half, n_half) in sign-interleaved byte order
    # so VALU prmt.b32 expands each uint32 directly into two E5M2 MMA B words.
    nibs = torch.stack((w & 0x0F, (w >> 4) & 0x0F), dim=-1)
    nibs = nibs.reshape(experts, n // 64, k_tiles, 4, 2, 8, 2, 2, 4, 4)
    nibs = nibs.permute(0, 1, 2, 3, 5, 8, 6, 4, 7, 9).reshape(experts, n // 64, k_tiles, 4, 32, 4, 8)
    m = nibs & 0x07
    sg = nibs & 0x08
    b0 = (m[..., 0] | sg[..., 4]) | ((m[..., 1] | sg[..., 0]) << 4)
    b1 = (m[..., 2] | sg[..., 5]) | ((m[..., 3] | sg[..., 1]) << 4)
    b2 = (m[..., 4] | sg[..., 6]) | ((m[..., 5] | sg[..., 2]) << 4)
    b3 = (m[..., 6] | sg[..., 7]) | ((m[..., 7] | sg[..., 3]) << 4)
    packed = torch.stack((b0, b1, b2, b3), dim=-1).contiguous().view(experts, n // 128, 2, k_tiles, 2048)
    packed = packed.permute(0, 1, 3, 2, 4).contiguous().view(experts, n // 128, k_tiles, 4096)

    # Order scales as (n128_group, k_tile, stripe[2], r[8], panel[4], kh[2], nh[2]):
    # 16 bytes (one uint4) per row-group r in full mode, or 4 bytes (one uint32) in compact mode.
    sc = sc.view(experts, n // 64, k_tiles, 4, 2, 8, 2).permute(0, 1, 2, 5, 3, 6, 4).contiguous()
    sc = sc.view(experts, n // 128, 2, k_tiles, 128).permute(0, 1, 3, 2, 4).contiguous().view(experts, n // 128, k_tiles, 256)

    stripes = sc.flatten(-2)
    origins = stripes.amin(-1)
    if int((stripes.amax(-1) - origins).max()) <= 3:
        delta = (sc - origins[..., None, None]).view(experts, n // 128, k_tiles, 2, 8, 4, 4)
        a, b, c, d = delta.unbind(-1)
        codes = (a | (b << 2) | (c << 4) | (d << 6)).reshape(experts, n // 128, k_tiles, 64)
        groups = n // 128
        payload = groups * k_tiles * (4096 + 64)
        footer = (groups * 4 + 127) // 128 * 128
        result = packed.new_empty((experts, payload + footer + W4A8_COMPACT_TRAILER_BYTES))
        packets = result[:, :payload].view(experts, groups, k_tiles, 4096 + 64)
        packets[..., :4096].copy_(packed)
        packets[..., 4096:].copy_(codes)
        tail = result[:, payload:payload + footer].view(torch.int32)
        tail[:, :groups].copy_(origins.int())
        tail[:, groups:].zero_()
        trailer = result[:, payload + footer:].view(torch.int32)
        trailer.zero_()
        trailer[:, 0] = W4A8_PACKED_MAGIC
        trailer[:, 1] = W4A8_PACKED_VERSION
        return result, inverse_scale
    return torch.cat((packed, sc), dim=-1), inverse_scale


def transform_weights_for_sp_moe(l1_weights, l2_weights, activation='swiglu'):
    """Pack W4A8 routed weights or the shared expert's E4M3 weights."""
    if activation != 'swiglu':
        raise ValueError('only SwiGLU is supported')
    for pair in (l1_weights, l2_weights):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(not isinstance(tensor, torch.Tensor) for tensor in pair)):
            raise ValueError('expected weight and scale tensor pairs')
    shared = l1_weights[0].dtype == torch.float8_e4m3fn
    pack = _pack_shared if shared else _pack_routed
    w1, w2 = l1_weights[0], l2_weights[0]
    if w1.ndim != (2 if shared else 3) or w1.shape[:-2] != w2.shape[:-2] or w1.ndim != w2.ndim:
        raise ValueError('expected two expert weight matrices with matching batch dimensions')
    hidden, width = w2.shape[-2:]
    intermediate = width if shared else width * 2
    check_weight_dimensions(hidden, intermediate)
    return (pack(l1_weights, 2 * intermediate, hidden, first=True),
            pack(l2_weights, hidden, intermediate, first=False))
