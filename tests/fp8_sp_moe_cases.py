"""W8A8 (PTPC & Blockwise) test cases, quantizers, and DeepGEMM parallel SE baselines."""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language import core

from sp_moe import (
    fp8_fp8_sp_moe as decode,
    get_symm_buffer_for_fp8_sp_moe as allocate,
    transform_weights_for_fp8_sp_moe as transform,
)
from sp_moe.layout.fp8_sp_moe import normalize_quantization

from .common import (
    MODEL_PRESETS,
    GroupedReference,
    ParallelPTPCSharedExpert,
    _ppu_sigmoid,
    _shared_quantizer,
    quantize_fp8_fp8_ptpc,
)


PRECISION = 'w8a8'


def quantize_fp8_ptpc_pre_dispatch(x: torch.Tensor):
    """Match DeepGEMM fp8_channelwise_mega_moe_pre_dispatch (IEEE div by 448.0, 1.0/scale)."""
    values = x.float()
    amax = values.abs().amax(dim=-1, keepdim=True).clamp_min(1.e-10)
    scale = amax / torch.full_like(amax, 448.0)
    inv = torch.ones_like(scale) / scale
    return (values * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale


@cache
def _blockwise_input_quantizer():
    from triton.language.extra.ppu.libdevice import rcp_rn

    @triton.jit
    def _quant_act_bw(X, Out, Scales, K: tl.constexpr):
        row = tl.program_id(0)
        grp = tl.program_id(1)
        col = grp * 128 + tl.arange(0, 128)
        vals = tl.load(X + row * K + col).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vals), 0), 1e-10)
        sf = amax * (1.0 / 448.0)
        inv = rcp_rn(sf)
        tl.store(Scales + row * (K // 128) + grp, sf)
        tl.store(Out + row * K + col, (vals * inv).to(tl.float8e4nv))

    def quantize(x: torch.Tensor):
        rows, k = x.shape
        out = torch.empty((rows, k), device=x.device, dtype=torch.float8_e4m3fn)
        scales = torch.empty((rows, k // 128), device=x.device, dtype=torch.float32)
        if rows:
            with torch.cuda.device(x.device):
                _quant_act_bw[(rows, k // 128)](x.contiguous(), out, scales, k, num_warps=4)
        return out, scales

    return quantize


def quantize_fp8_blockwise_act(x: torch.Tensor):
    """Match DeepGEMM fp8_blockwise_mega_moe_pre_dispatch 1x128 FP8 quantization bit-for-bit."""
    return _blockwise_input_quantizer()(x)


def quantize_fp8_blockwise_weight(w: torch.Tensor):
    """Quantize 2-D [N, K] or 3-D [E, N, K] BF16 weights to E4M3 with 128x128 FP32 scales."""
    leading = w.shape[:-2]
    n, k = w.shape[-2:]
    blk = w.float().reshape(*leading, n // 128, 128, k // 128, 128)
    amax = blk.abs().amax(dim=(-3, -1)).clamp_min(1.e-10)
    scale = amax / 448.0
    q = (blk / scale[..., :, None, :, None]).clamp(-448.0, 448.0).reshape(*leading, n, k).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


@cache
def _blockwise_shared_quantizer():
    """Fused BF16 SwiGLU + 1x128 FP8 quantization producing MN-major scales for DeepGEMM fp8_gemm_nt."""
    from triton.language.extra.ppu.libdevice import rcp_rn

    @triton.jit
    def _silu_mul_block_quant(X, Y, Scales, N: tl.constexpr, STRIDE_M, LIMIT: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0)
        grp = tl.program_id(1)
        col = grp * 128 + tl.arange(0, 128)
        start = X + row * 2 * N
        gate = tl.load(start + col).to(tl.float32)
        up = tl.load(start + N + col).to(tl.float32)
        if LIMIT is not None:
            limit = tl.full((), LIMIT, tl.bfloat16).to(tl.float32)
            gate = tl.minimum(gate, limit)
            up = tl.maximum(tl.minimum(up, limit), -limit)
        sigmoid = _ppu_sigmoid(gate)
        if LIMIT is None or LIMIT * (2.0 ** -100) >= EPS:
            sigmoid = tl.where(gate <= -89.0, 0.0, sigmoid)
        silu = (gate * sigmoid).to(tl.bfloat16)
        y = (silu.to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(y), 0), EPS)
        scale = amax * (1.0 / 448.0)
        inv = rcp_rn(scale)
        # Store MN-major [N//128, M] so transposed view (M, N//128) is already TMA-aligned!
        tl.store(Scales + grp * STRIDE_M + row, scale)
        tl.store(Y + row * N + col, (y * inv).to(tl.float8e4nv))

    def silu_and_mul_post_block_quant_fp8(gateup, swiglu_limit=None, eps=1e-10):
        rows, width = gateup.shape
        n = width // 2
        out = torch.empty((rows, n), device=gateup.device, dtype=torch.float8_e4m3fn)
        # Align M stride to 4 floats (16 bytes) for TMA/MN-major DeepGEMM fp8_gemm_nt compatibility.
        stride_m = (rows + 3) // 4 * 4 if rows else 0
        scales_storage = torch.empty((n // 128, stride_m), device=gateup.device, dtype=torch.float32)
        scales = scales_storage[:, :rows].transpose(0, 1)  # shape (rows, n//128), stride (1, stride_m)
        if rows:
            with torch.cuda.device(gateup.device):
                _silu_mul_block_quant[(rows, n // 128)](
                    gateup.contiguous(), out, scales_storage, n, stride_m, swiglu_limit, eps, num_warps=4)
        return out, scales

    return silu_and_mul_post_block_quant_fp8


class ParallelBlockwiseSharedExpert:
    """Run W8A8 Blockwise (1x128 x 128x128) SE on a side stream alongside MegaMoE."""

    def __init__(self, deep_gemm, w1, w2, capacity):
        self.deep_gemm = deep_gemm
        self.gemm = deep_gemm.fp8_gemm_nt
        self.w1, self.w2 = w1, w2
        hidden, inter = w2[0].shape
        self.gate_up = w1[0].new_empty((capacity, 2 * inter), dtype=torch.bfloat16)
        self.output = w2[0].new_empty((capacity, hidden), dtype=torch.bfloat16)
        self.side, self.spare = torch.cuda.Stream(), torch.cuda.Stream()

    def bind(self, routed_step, routed, inputs, clamp, *, out):
        tokens = routed.size(0)
        if not tokens:
            return routed_step
        swiglu = _blockwise_shared_quantizer()
        x_in = inputs[0][:tokens]
        # Pre-align input scales MN-major outside the timed step so baseline pays zero transpose overhead.
        sf_in = self.deep_gemm.get_mn_major_tma_aligned_tensor(inputs[1][:tokens])
        gate_up, output = self.gate_up[:tokens], self.output[:tokens]

        def parallel_step():
            caller = torch.cuda.current_stream()
            side = self.side if self.side != caller else self.spare
            side.wait_stream(caller)
            routed_step()
            with torch.cuda.stream(side):
                self.gemm((x_in, sf_in), self.w1, gate_up)
                mid = swiglu(gate_up, swiglu_limit=clamp)
                self.gemm(mid, self.w2, output)
            caller.wait_stream(side)
            torch.add(routed, output, out=out)

        return parallel_step


def make_w8a8_workload(rank, ranks, capacity, geometry, *, quantization='channelwise',
                       shared=False, shared_quantization=None, skew=False, weight_seed=None):
    quant = normalize_quantization(quantization)
    shared_quant = normalize_quantization(shared_quantization or quant) if shared else None
    torch.manual_seed(20261109 + rank)
    device = 'cuda'
    hidden, intermediate, num_experts, topk = geometry
    experts = num_experts // ranks
    x = (torch.randn(capacity, hidden, device=device) * .1).bfloat16()
    generator = torch.Generator().manual_seed(777 + 131 * rank)
    ids = torch.stack([torch.randperm(num_experts, generator=generator)[:topk] for _ in range(capacity)]).cuda()
    if skew:
        ids[:] = torch.arange(topk, device=device)
    weights = torch.rand(capacity, topk, generator=generator).cuda()
    weights /= weights.sum(-1, keepdim=True)
    if weight_seed is not None:
        torch.manual_seed(weight_seed)

    def routed_weight(n, k):
        raw = (torch.randn((experts, n, k), device=device) * .02).bfloat16()
        if quant == 'blockwise':
            return quantize_fp8_blockwise_weight(raw)
        return quantize_fp8_fp8_ptpc(raw)

    shapes = ((2 * intermediate, hidden), (hidden, intermediate))
    routed = tuple(routed_weight(n, k) for n, k in shapes)
    shared_weights = None
    if shared:
        if shared_quant == 'blockwise':
            shared_weights = tuple(
                quantize_fp8_blockwise_weight((torch.randn(shape, device=device) * .02).bfloat16())
                for shape in shapes)
        else:
            shared_weights = tuple(
                quantize_fp8_fp8_ptpc((torch.randn(shape, device=device) * .02).bfloat16())
                for shape in shapes)
    return x, ids, weights, routed, shared_weights


def quantize_routed_input(x: torch.Tensor, quantization: str):
    if normalize_quantization(quantization) == 'blockwise':
        return quantize_fp8_blockwise_act(x)
    return quantize_fp8_ptpc_pre_dispatch(x)


def quantize_shared_input(x: torch.Tensor, shared_quantization: str):
    if normalize_quantization(shared_quantization) == 'blockwise':
        return quantize_fp8_blockwise_act(x)
    return quantize_fp8_fp8_ptpc(x)


def make_parallel_se(deep_gemm, shared_weights, capacity, shared_quantization: str):
    if normalize_quantization(shared_quantization) == 'blockwise':
        return ParallelBlockwiseSharedExpert(deep_gemm, *shared_weights, capacity)
    return ParallelPTPCSharedExpert(deep_gemm, *shared_weights, capacity)


@core.extern
def _ppu_rcp(x, _semantic=None):
    return core.extern_elementwise(
        "", "", [x], {(tl.float32,): ("llvm.ppu.rcp.f32", tl.float32)},
        is_pure=True, _semantic=_semantic)


@triton.jit
def _fp8_ptpc_gemm_fp32(X, W, Out, M, N: tl.constexpr, K: tl.constexpr):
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


@triton.jit
def _fp8_blockwise_gemm_fp32(X, XS, W, WS, Out, M, N: tl.constexpr, K: tl.constexpr):
    expert = tl.program_id(2).to(tl.int64)
    rows = expert * M + tl.program_id(1) * 16 + tl.arange(0, 16)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    n_blk = tl.program_id(0) // 2
    k_blocks: tl.constexpr = K // 128
    acc = tl.full((16, 64), 0., tl.float32)
    for kb in range(k_blocks):
        partial = tl.full((16, 64), 0., tl.float32)
        for sub in range(4):
            k = (kb * 4 + sub) * 32 + tl.arange(0, 32)
            x = tl.load(X + rows[:, None] * K + k[None, :])
            w = tl.load(W + (expert * N + cols[:, None]) * K + k[None, :])
            partial = tl.dot(x, tl.trans(w), partial)
        sfa = tl.load(XS + rows * k_blocks + kb)
        sfb = tl.load(WS + (expert * (N // 128) + n_blk) * k_blocks + kb)
        acc = tl.fma(partial, sfa[:, None] * sfb, acc)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc)


@cache
def _ptpc_mid_quantizer():
    from triton.language.extra.ppu.libdevice import rcp_rn

    @triton.jit
    def _quant_mid_ptpc(X, Out, SF, N: tl.constexpr, BLOCK: tl.constexpr, FAST_MATH: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        x = tl.load(X + row * N + col, col < N, other=0.).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), 0), 1.e-10)
        if FAST_MATH:
            scale = amax * _ppu_rcp(tl.full((), 448., tl.float32))
            inv = _ppu_rcp(scale)
        else:
            scale = tl.div_rn(amax, tl.full((), 448., tl.float32))
            inv = rcp_rn(scale)
        tl.store(SF + row, scale)
        tl.store(Out + row * N + col, (x * inv).to(tl.float8e4nv), col < N)

    return _quant_mid_ptpc


@cache
def _bw_mid_quantizer():
    @triton.jit
    def _quant_mid_bw(X, Out, SF, N: tl.constexpr, FAST_MATH: tl.constexpr):
        row = tl.program_id(0)
        grp = tl.program_id(1)
        col = grp * 128 + tl.arange(0, 128)
        x = tl.load(X + row * N + col)
        amax = tl.maximum(tl.max(tl.abs(x), 0), 1.e-10)
        scale = amax * (1.0 / 448.0)
        if FAST_MATH:
            inv = 448.0 * _ppu_rcp(amax)
        else:
            inv = tl.div_rn(tl.full((), 448.0, tl.float32), amax)
        tl.store(SF + row * (N // 128) + grp, scale)
        tl.store(Out + row * N + col, (x * inv).to(tl.float8e4nv))

    return _quant_mid_bw


class FP8GroupedReference(GroupedReference):
    """Independent Triton FP8 MMA reference for W8A8 PTPC & Blockwise routed MoE."""
    unit_scale = 0.0

    def __init__(self, w1, w1_sf, w2, w2_sf, rank, ranks, *, quantization='channelwise', fast_math=True):
        super().__init__(rank, ranks)
        self.quant = normalize_quantization(quantization)
        self.fast_math = fast_math
        self.w1 = (w1, w1_sf)
        self.w2 = (w2, w2_sf)

    def _gate_up(self, x, sf):
        experts, m, k = x.shape
        w1, w1_sf = self.w1
        n = w1.size(1)
        out = torch.empty((experts, m, n), dtype=torch.float32, device=x.device)
        if self.quant == 'blockwise':
            _fp8_blockwise_gemm_fp32[(n // 64, m // 16, experts)](
                x.view(torch.float8_e4m3fn), sf, w1, w1_sf, out, m, n, k, num_warps=1)
            return out
        _fp8_ptpc_gemm_fp32[(n // 64, m // 16, experts)](
            x.view(torch.float8_e4m3fn), w1, out, m, n, k, num_warps=1)
        return (out * sf) * w1_sf.squeeze(-1)[:, None, :]

    def quantize_mid(self, activation):
        rows, n = activation.shape
        out = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=activation.device)
        if self.quant == 'blockwise':
            sf = torch.empty((rows, n // 128), dtype=torch.float32, device=activation.device)
            if rows:
                _bw_mid_quantizer()[(rows, n // 128)](activation, out, sf, n, self.fast_math, num_warps=4)
            return out, sf
        sf = torch.empty((rows, 1), dtype=torch.float32, device=activation.device)
        if rows:
            _ptpc_mid_quantizer()[(rows,)](
                activation, out, sf, n, triton.next_power_of_2(n), self.fast_math, num_warps=4)
        return out, sf

    def _project(self, x, sf, weight, out, counts, m):
        experts, _, k = x.shape
        w2, w2_sf = weight
        n = w2.size(1)
        tmp = torch.empty((experts, m, n), dtype=torch.float32, device=x.device)
        if self.quant == 'blockwise':
            _fp8_blockwise_gemm_fp32[(n // 64, m // 16, experts)](
                x.view(torch.float8_e4m3fn), sf, w2, w2_sf, tmp, m, n, k, num_warps=1)
            out.copy_(tmp.bfloat16())
            return
        _fp8_ptpc_gemm_fp32[(n // 64, m // 16, experts)](
            x.view(torch.float8_e4m3fn), w2, tmp, m, n, k, num_warps=1)
        out.copy_(((tmp * sf) * w2_sf.squeeze(-1)[:, None, :]).bfloat16())


class FP8SharedReference:
    """Independent shared-expert reference (PTPC or Blockwise) using deep_gemm.fp8_gemm_nt."""

    def __init__(self, deep_gemm, w1, w2, capacity, shared_quantization: str):
        self.deep_gemm = deep_gemm
        self.gemm = deep_gemm.fp8_gemm_nt
        self.quant = normalize_quantization(shared_quantization)
        self.w1, self.w2 = w1, w2
        hidden, inter = w2[0].shape
        self.gate_up = w1[0].new_empty((capacity, 2 * inter), dtype=torch.bfloat16)
        self.output = w2[0].new_empty((capacity, hidden), dtype=torch.bfloat16)

    def __call__(self, tokens, inputs, *, clamp=None):
        output = self.output[:tokens]
        if not tokens:
            return output
        if self.quant == 'blockwise':
            x_in = inputs[0][:tokens]
            sf_in = self.deep_gemm.get_mn_major_tma_aligned_tensor(inputs[1][:tokens])
            self.gemm((x_in, sf_in), self.w1, self.gate_up[:tokens])
            mid = _blockwise_shared_quantizer()(self.gate_up[:tokens], swiglu_limit=clamp)
            self.gemm(mid, self.w2, output)
            return output
        self.gemm(tuple(t[:tokens] for t in inputs), self.w1, self.gate_up[:tokens])
        mid = _shared_quantizer()(self.gate_up[:tokens], swiglu_limit=clamp)
        self.gemm(mid, self.w2, output)
        return output
