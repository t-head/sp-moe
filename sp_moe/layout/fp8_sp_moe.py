"""W8A8 (PTPC and Blockwise) activation views and weight packing."""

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


def normalize_quantization(quantization: str | None) -> str:
    if quantization is None:
        return 'channelwise'
    if quantization in ('channelwise', 'ptpc'):
        return 'channelwise'
    if quantization == 'blockwise':
        return 'blockwise'
    raise ValueError(f"Unsupported W8A8 quantization {quantization!r}; expected 'channelwise' ('ptpc') or 'blockwise'")


@dataclass(frozen=True)
class BufferView:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass(frozen=True)
class FP8SPBufferLayout:
    ranks: int
    experts: int
    capacity: int
    topk: int
    hidden: int
    blockwise: bool = False

    @property
    def local_experts(self) -> int:
        return self.experts // self.ranks

    @property
    def max_routes(self) -> int:
        return self.capacity * self.ranks * self.topk

    @property
    def header_bytes(self) -> int:
        peers = max(LOCAL_RANKS, self.ranks)
        return align(4 * peers * 4, HEADER_BYTES)

    @cached_property
    def views(self) -> tuple[BufferView, ...]:
        capacity, topk, hidden = self.capacity, self.topk, self.hidden
        words = 2 * self.local_experts + capacity * topk
        sf_shape = (capacity, hidden // 128) if self.blockwise else (capacity, 1)
        specs = (
            ('x', (capacity, hidden), torch.float8_e4m3fn, 1),
            ('x_sf', sf_shape, torch.float32, 4),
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
        raise ValueError(f'expected contiguous {dtype} {shape} on {device}, got {getattr(tensor, "dtype", None)} {getattr(tensor, "shape", None)}')
    if tensor.is_neg():
        raise ValueError('SP MoE does not support negative views')
    return tensor


def check_weight_dimensions(hidden: int, intermediate: int) -> None:
    if not (1024 <= hidden <= 8192 and hidden % 512 == 0
            and intermediate >= 256 and intermediate % 128 == 0):
        raise ValueError('expected hidden in [1024, 8192] aligned to 512 and intermediate >= 256 aligned to 128')


def _pack_matrix(weight, n, k_tiles, fragment_bytes, first):
    leading = weight.shape[:-2]
    # K tile, warp lane and four packed registers in TC02 instruction order.
    packed = weight.view(torch.uint8).reshape(-1, n // 16, 2, 8, k_tiles, 2, 4, fragment_bytes // 128)
    packed = packed.permute(0, 1, 4, 3, 6, 2, 5, 7).contiguous()
    # A packed W1 N128 stripe pairs 64 gate channels with their 64 up channels.
    # A W2 stripe holds 128 consecutive output channels.
    if first:
        packed = packed.view(-1, 2, n // 64, 2, k_tiles, fragment_bytes).permute(0, 2, 4, 1, 3, 5)
    else:
        packed = packed.view(-1, n // 64, 4, k_tiles, fragment_bytes).permute(0, 1, 3, 2, 4)
    packed = packed.contiguous().view(*leading, n // 16, k_tiles, fragment_bytes)
    return packed


def _packet(tensor, n, k_tiles, slice_bytes):
    """Each AIU transfer covers two N64 groups at the same K64 position."""
    slices = 2
    leading = tensor.shape[:-3]
    pairs = n // 128
    grouped = tensor.view(-1, pairs, 2, k_tiles // slices, slices, slice_bytes)
    return grouped.permute(0, 1, 3, 2, 4, 5).contiguous().reshape(*leading, pairs, k_tiles // slices, 2 * slices * slice_bytes)


def _pack_fp8_pair(pair, n, k, *, first, blockwise):
    weight, scale = pair
    leading = weight.shape[:-2]
    _check_tensor(weight, (*leading, n, k), torch.float8_e4m3fn, weight.device)
    expected_sf = (*leading, n // 128, k // 128) if blockwise else (*leading, n, 1)
    _check_tensor(scale, expected_sf, torch.float32, weight.device)
    k_tiles = k // 32
    packed = _pack_matrix(weight, n, k_tiles, 512, first)
    return _packet(packed, n, k_tiles, 2048), scale


def transform_weights_for_fp8_sp_moe(l1_weights, l2_weights, activation='swiglu', *, quantization='channelwise'):
    """Pack W8A8 routed (3-D) or shared-expert (2-D) E4M3 weights for PTPC or blockwise SP MoE."""
    if activation != 'swiglu':
        raise ValueError('only SwiGLU is supported')
    quant = normalize_quantization(quantization)
    blockwise = quant == 'blockwise'
    for pair in (l1_weights, l2_weights):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(not isinstance(tensor, torch.Tensor) for tensor in pair)):
            raise ValueError('expected weight and scale tensor pairs')
    w1, w2 = l1_weights[0], l2_weights[0]
    if w1.ndim not in (2, 3) or w1.ndim != w2.ndim or w1.shape[:-2] != w2.shape[:-2]:
        raise ValueError('expected matching 2-D (shared) or 3-D (routed) expert weight matrices')
    hidden, intermediate = w2.shape[-2:]
    if w1.shape[-2:] != (2 * intermediate, hidden):
        raise ValueError('L1 and L2 weight shapes must be [..., 2*I, H] and [..., H, I]')
    check_weight_dimensions(hidden, intermediate)
    return (_pack_fp8_pair(l1_weights, 2 * intermediate, hidden, first=True, blockwise=blockwise),
            _pack_fp8_pair(l2_weights, hidden, intermediate, first=False, blockwise=blockwise))
