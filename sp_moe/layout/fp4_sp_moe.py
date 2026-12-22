"""W4A4 activation views and weight packing."""

from dataclasses import dataclass
from functools import cached_property
from math import prod

import torch


LOCAL_RANKS, MAX_RANKS = 8, 64
MAX_RETURN_SLOTS = 1 << 26
HEADER_BYTES = 256
WEIGHT_PACKET_BYTES = 8192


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
class FP4SPBufferLayout:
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
            ('x', (capacity, hidden // 2), torch.uint8, 1),
            ('x_sf', (capacity, hidden // 32), torch.uint8, 1),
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


def _pack_matrix(weight, n, k_tiles, fragment_bytes, first):
    leading = weight.shape[:-2]
    # K tile, warp lane and four packed registers in instruction order.
    packed = weight.view(torch.uint8).reshape(-1, n // 16, 2, 8, k_tiles, 2, 4, fragment_bytes // 128)
    packed = packed.permute(0, 1, 4, 3, 6, 2, 5, 7).contiguous()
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


def _packet(tensor, n, k_tiles, slice_bytes):
    """Each AIU transfer covers two N64 groups at the same K position."""
    slices = 2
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
    k_tiles = k // 64
    packed = _pack_matrix(weight, n, k_tiles, 512, first)
    scale = _pack_scales(scale, n, k_tiles, 2, first)
    packed = _packet(packed, n, k_tiles, 2048)
    scale = _packet(scale, n, k_tiles, 128)
    if weight.size(0) > 0:
        # One exponent origin per N128 stripe. Check the full K range
        # before selecting this representation. All four UE8M0 exponents
        # in a byte are reconstructed by independent integer additions.
        exponents = scale.flatten(-2)
        low = exponents.amin(-1)
        if int((exponents.amax(-1) - low).max()) <= 3:
            parts = (scale - low[..., None, None]).chunk(4, dim=-1)
            deltas = parts[0] | (parts[1] << 2) | (parts[2] << 4) | (parts[3] << 6)
            origins = low.to(torch.int32) * 0x01010101
            return torch.cat((packed, deltas), dim=-1), origins.contiguous()
    packed = torch.cat((packed, scale), dim=-1)
    scale = packed[..., WEIGHT_PACKET_BYTES:]
    return packed, scale


def transform_weights_for_fp4_sp_moe(l1_weights, l2_weights, activation='swiglu'):
    """Pack W4A4 routed weights or the shared expert's E4M3 weights."""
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
