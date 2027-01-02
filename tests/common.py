"""Shared SP MoE inputs, references, and accuracy checks."""

import argparse
from collections import defaultdict
from datetime import timedelta
from functools import cache
import json
import math
import os
from pathlib import Path
import subprocess
from typing import NamedTuple, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language import core

DEFAULT_TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
EAGER_REPEATS_PER_VARIANT = 3
SCALE_SPANS = ((3, 3), (3, 4), (4, 3), (26, 26))
FLASH41_READINESS_TOKENS = (
    0, 1, 2, 3, 8, 9, 17, 31, 32, 33, 39, 40, 63, 64, 65,
    71, 72, 73, 95, 96, 97, 123, 124, 128, 129, 139, 140, 159, 160, 161, 191, 193,
    220, 221, 255, 256,
)
MODEL_PRESETS = {
    'dsv4.1-flash': (5120, 2304, 384, 6),
    'dsv4-flash': (4096, 2048, 256, 6),
}


def _ue8m0_scale(amax: torch.Tensor, headroom: float, min_exp: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pick the UE8M0 power-of-two scale covering `amax / 2**headroom`."""
    log2 = torch.ceil(torch.log2(amax.clamp_min(2 ** -40)) - headroom)
    exponent = (log2 + 127).clamp(min_exp, 254)
    return torch.exp2(exponent - 127.0), exponent.to(torch.uint8)


def _pack_fp4_rne(values, negative):
    """Pack the final two dimensions as E2M1 with ties to even."""
    magnitude = values.abs()
    boundaries = values.new_tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    codes = torch.bucketize(magnitude.contiguous(), boundaries, out_int32=True)
    # bucketize picks the lower code. Only odd lower codes need rounding up.
    codes += (magnitude == .75) | (magnitude == 1.75) | (magnitude == 3.5)
    nibbles = codes.to(torch.uint8) | (negative.to(torch.uint8) << 3)
    return (nibbles[..., ::2] | (nibbles[..., 1::2] << 4)).flatten(-2)


def quant_mxfp4(x: torch.Tensor, group: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-group MXFP4 with nearest-even E2M1 codes and UE8M0 scales.

    Returns packed (..., K/2) uint8 and UE8M0 bytes (..., K/group) uint8.
    Used only for routed weights. Each precision quantizes its own input activations.
    """
    shape, k = x.shape[:-1], x.shape[-1]
    w = x.float().reshape(*shape, k // group, group)
    amax = w.abs().amax(-1)
    scale, code = _ue8m0_scale(amax, 2.0, 113)  # Reserve headroom above magnitude four.
    q = w / scale.unsqueeze(-1)
    return _pack_fp4_rne(q, q < 0), code.contiguous()


def _gather(tensor, ranks):
    local = tensor.cpu().contiguous()
    gathered = [torch.empty_like(local) for _ in range(ranks)]
    dist.all_gather(gathered, local)
    return torch.stack(gathered)


def _unpack_down_output(tensor):
    return tensor.unflatten(-1, (tensor.shape[-1] // 64, 4, 8, 2)).transpose(-3, -2).reshape_as(tensor)


@core.extern
def _ppu_sigmoid(x, _semantic=None):
    # Expanding the native sigmoid into exp and division changes rounding near quantization boundaries.
    return core.extern_elementwise(
        "", "", [x], {(tl.float32,): ("llvm.ppu.sgmd.f32", tl.float32)},
        is_pure=True, _semantic=_semantic)


@triton.jit
def _swiglu(GateUp, Out, N: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    gate = tl.load(GateUp + row * 2 * N + col)
    up = tl.load(GateUp + row * 2 * N + N + col)
    tl.store(Out + row * N + col, (gate * _ppu_sigmoid(gate)) * up)


class GroupedReference:
    """Group and return rows in source order, using each precision's own GEMM and quantizer."""

    def __init__(self, rank, ranks):
        self.rank = rank
        self.ranks = ranks

    def __call__(self, packed, scales, ids, weights, token_counts=None, *, clamp=None):
        bound, topk = ids.shape
        tokens = bound if token_counts is None else token_counts[self.rank]
        experts, hidden, _ = self.w2[0].shape
        if bound == 0:
            self.counts = packed.new_zeros((experts,), dtype=torch.int32)
            self.slots = torch.empty((0, topk, hidden), dtype=torch.bfloat16, device=packed.device)
            return torch.empty((0, hidden), dtype=torch.bfloat16, device='cuda')
        routes = _gather(ids, self.ranks).reshape(self.ranks, -1)
        owners = routes // experts
        valid = (routes >= 0) & (routes < self.ranks * experts)
        local_routes = (owners == self.rank) & valid
        if token_counts is not None:
            positions = torch.arange(bound * topk, device='cpu')
            limits = torch.tensor(token_counts, device='cpu') * topk
            local_routes &= positions < limits[:, None]
        routed = local_routes.nonzero()
        local_ids = routes[routed[:, 0], routed[:, 1]].long() % experts
        counts = torch.bincount(local_ids, minlength=experts)
        order = local_ids.argsort(stable=True)
        starts = counts.cumsum(0) - counts
        offsets = torch.arange(order.numel(), device='cpu') - starts[local_ids[order]]
        rows = torch.empty_like(offsets)
        rows[order] = offsets
        # Pad the masked GEMM buffers to the actual maximum expert load.
        m = max(16, ((int(counts.max()) + 15) // 16) * 16)
        coordinates = (local_ids.cuda(), rows.cuda())
        source = routed[:, 0], routed[:, 1] // topk
        x = packed.view(torch.uint8).new_zeros((experts, m, packed.shape[-1]))
        sf = scales.new_full((experts, m, scales.shape[-1]), self.unit_scale)
        x[coordinates] = _gather(packed.view(torch.uint8), self.ranks)[source].cuda()
        sf[coordinates] = _gather(scales, self.ranks)[source].cuda()
        self.counts = counts.to(device=packed.device, dtype=torch.int32)
        if routed.numel():
            gate_up = self._gate_up(x, sf)[coordinates]
            if clamp is not None:
                if packed.dtype == torch.float8_e4m3fn:
                    clamp = torch.tensor(clamp, dtype=torch.bfloat16, device='cpu').item()
                gate, up = gate_up.chunk(2, dim=-1)
                gate.clamp_max_(clamp)
                up.clamp_(-clamp, clamp)
            n = gate_up.size(1) // 2
            activation = gate_up.new_empty((gate_up.size(0), n))
            _swiglu[(n // 128, len(activation))](gate_up, activation, n)
            mid, mid_sf = self.quantize_mid(activation)
            grouped_mid = x.new_zeros((experts, m, mid.shape[-1]))
            grouped_mid_sf = sf.new_full((experts, m, mid_sf.shape[-1]), self.unit_scale)
            grouped_mid[coordinates] = mid.view(torch.uint8)
            grouped_mid_sf[coordinates] = mid_sf
            l2 = gate_up.new_empty((experts, m, hidden), dtype=torch.bfloat16)
            self._project(grouped_mid, grouped_mid_sf, self.w2, l2, self.counts, m)
            contributions = l2[coordinates].cpu()
        else:
            contributions = torch.empty((0, hidden), dtype=torch.bfloat16, device='cpu')

        # Exchange BF16 contributions back in source rank/slot order.
        send = contributions.contiguous().view(torch.uint8)
        valid_slots = valid[self.rank, :tokens * topk].nonzero().flatten()
        recv = torch.empty((len(valid_slots), 2 * hidden), dtype=torch.uint8, device='cpu')
        source_owners = owners[self.rank, valid_slots]
        recv_splits = torch.bincount(source_owners.long(), minlength=self.ranks).tolist()
        send_splits = torch.bincount(routed[:, 0], minlength=self.ranks).tolist()
        dist.all_to_all_single(recv, send, recv_splits, send_splits)
        slots = torch.zeros((tokens * topk, hidden), dtype=torch.bfloat16, device='cuda')
        slots[valid_slots[source_owners.argsort(stable=True)].cuda()] = recv.view(torch.bfloat16).cuda()
        self.slots = slots.view(tokens, topk, hidden)
        result = torch.zeros((tokens, hidden), dtype=torch.float32, device='cuda')
        live = valid[self.rank, :tokens * topk].view(tokens, topk).cuda()
        # A skipped slot must preserve the accumulator, including the sign of zero.
        if packed.dtype == torch.float8_e4m3fn:
            live &= weights[:tokens] != 0
        for slot, contribution in enumerate(self.slots.unbind(dim=1)):
            score = weights[:tokens, slot:slot + 1]
            updated = torch.addcmul(result, contribution.float(), score)
            result = torch.where(live[:, slot:slot + 1], updated, result)
        return result.bfloat16()


def quantize_fp8_fp8_ptpc(x):
    """E4M3 with one FP32 scale per activation token or weight channel."""
    x = x.float()
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.e-10) / 448.
    return (x * scale.reciprocal()).clamp(-448., 448.).to(torch.float8_e4m3fn), scale


class _PTPCBuffers:
    def __init__(self, deep_gemm, w1, w2, capacity):
        self.gemm = deep_gemm.fp8_gemm_nt
        self.w1, self.w2 = w1, w2
        hidden, inter = w2[0].shape
        self.gate_up = w1[0].new_empty((capacity, 2 * inter), dtype=torch.bfloat16)
        self.output = w2[0].new_empty((capacity, hidden), dtype=torch.bfloat16)


class FP8FP8PTPCSharedExpert(_PTPCBuffers):
    """Independent shared expert with DeepGEMM and a Torch SwiGLU reference."""

    def __call__(self, tokens, inputs, *, clamp=None):
        output = self.output[:tokens]
        if tokens:
            self.gemm(tuple(t[:tokens] for t in inputs), self.w1, self.gate_up[:tokens])
            gate, up = self.gate_up[:tokens].chunk(2, dim=-1)
            if clamp is not None:
                gate = gate.clamp_max(clamp)
                up = up.clamp(-clamp, clamp)
            gate = gate.float()
            mid = quantize_fp8_fp8_ptpc((gate * gate.sigmoid()).bfloat16() * up)
            self.gemm(mid, self.w2, output)
        return output


@cache
def _shared_quantizer():
    """Build the shared expert quantizer on first use."""
    from triton.language.extra.ppu.libdevice import rcp_rn

    @triton.jit
    def _shared_swiglu(start, col, N: tl.constexpr, LIMIT: tl.constexpr, EPS: tl.constexpr):
        gate = tl.load(start + col, col < N, other=0.).to(tl.float32)
        up = tl.load(start + N + col, col < N, other=0.).to(tl.float32)
        if LIMIT is not None:
            limit = tl.full((), LIMIT, tl.bfloat16).to(tl.float32)
            gate = tl.minimum(gate, limit)
            up = tl.maximum(tl.minimum(up, limit), -limit)
        sigmoid = _ppu_sigmoid(gate)
        # FP32 exp(-gate) overflows at BF16 gate <= -89. The native SiLU
        # tail is below 2^-120 in magnitude. If LIMIT * 2^-100 < EPS,
        # it cannot affect amax after flooring or reach the E4M3 midpoint (2^-10).
        if LIMIT is None or LIMIT * (2. ** -100) >= EPS:
            sigmoid = tl.where(gate <= -89., 0., sigmoid)
        silu = (gate * sigmoid).to(tl.bfloat16)
        return (silu.to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _silu_mul_quant(X, Y, Scales, N: tl.constexpr, BLOCK: tl.constexpr, TAIL: tl.constexpr,
                        LIMIT: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0)
        start = X + row * 2 * N
        dest = Y + row * N
        col = tl.arange(0, BLOCK)
        y = _shared_swiglu(start, col, N, LIMIT, EPS)
        if TAIL:
            # For width 2304, fold 2048 values into 256 maxima, then merge the
            # remaining 256 before a single cross-warp reduction.
            rest = BLOCK + tl.arange(0, TAIL)
            y_tail = _shared_swiglu(start, rest, N, LIMIT, EPS)
            local = tl.max(tl.reshape(tl.abs(y), (TAIL, BLOCK // TAIL)), 1)
            amax = tl.max(tl.maximum(local, tl.abs(y_tail)), 0)
        else:
            amax = tl.max(tl.abs(y), 0)
        scale = tl.maximum(amax, EPS) / 448.0
        # Match the reference FP32 reciprocal at FP8 rounding boundaries.
        inv = rcp_rn(scale)
        tl.store(Scales + row, scale)
        tl.store(dest + col, (y * inv).to(tl.float8e4nv))
        if TAIL:
            tl.store(dest + rest, (y_tail * inv).to(tl.float8e4nv), rest < N)

    def silu_and_mul_post_per_token_quant_fp8(gateup, swiglu_limit=None, eps=1e-10):
        """Convert BF16 [gate, up] to E4M3 activations and one FP32 scale per token."""
        if gateup.ndim != 2 or gateup.dtype != torch.bfloat16 or not gateup.is_cuda:
            raise ValueError('expected a 2-D BF16 tensor on a Sail PPU')
        rows, width = gateup.shape
        if not width or width % 16:
            raise ValueError('expected a positive intermediate width divisible by 8')
        n = width // 2
        out = torch.empty((rows, n), device=gateup.device, dtype=torch.float8_e4m3fn)
        scales = torch.empty((rows, 1), device=gateup.device, dtype=torch.float32)
        if rows:
            block = 1 << (n.bit_length() - 1)
            tail = triton.next_power_of_2(n - block) if n > block else 0
            # Small decode batches benefit from more warps per row. Larger ones
            # keep more rows resident with four warps.
            with torch.cuda.device(gateup.device):
                _silu_mul_quant[(rows,)](gateup.contiguous(), out, scales, n, block, tail,
                                         swiglu_limit, eps, num_warps=8 if rows <= 64 else 4)
        return out, scales

    return silu_and_mul_post_per_token_quant_fp8


class ParallelPTPCSharedExpert(_PTPCBuffers):
    """Run PTPC on a side stream alongside the routed MegaMoE step."""

    def __init__(self, deep_gemm, w1, w2, capacity):
        super().__init__(deep_gemm, w1, w2, capacity)
        # Graph capture can pick the same pooled stream as the first choice.
        self.side, self.spare = torch.cuda.Stream(), torch.cuda.Stream()

    def bind(self, routed_step, routed, inputs, clamp, *, out):
        tokens = routed.size(0)
        if not tokens:
            # An empty source rank still participates in routed communication.
            return routed_step
        swiglu = _shared_quantizer()
        inputs = tuple(tensor[:tokens] for tensor in inputs)
        gate_up, output = self.gate_up[:tokens], self.output[:tokens]

        def parallel_step():
            caller = torch.cuda.current_stream()
            side = self.side if self.side != caller else self.spare
            # Fork before pre-dispatch. Join before both the BF16 sum and the timing event.
            side.wait_stream(caller)
            routed_step()
            with torch.cuda.stream(side):
                self.gemm(inputs, self.w1, gate_up)
                quantized = swiglu(gate_up, swiglu_limit=clamp)
                self.gemm(quantized, self.w2, output)
            caller.wait_stream(side)
            torch.add(routed, output, out=out)

        return parallel_step


def parse_clamp(value):
    value = float(value)
    if not 0 <= value <= torch.finfo(torch.float32).max:
        raise argparse.ArgumentTypeError('expected a finite, nonnegative activation clamp in FP32 range')
    return value


def init_dist():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('gloo', timeout=timedelta(minutes=15))
    return dist.group.WORLD


def workload(rank, ranks, capacity, geometry, *, shared_fp8_fp8_ptpc, skew=False, weight_seed=None,
             ptpc_gate_up=None):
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
        weight = torch.empty((experts, n, k // 2), dtype=torch.uint8, device=device)
        scales = torch.empty((experts, n, k // 32), dtype=torch.uint8, device=device)
        for start in range(0, experts, 8):
            end = min(start + 8, experts)
            src = (torch.randn((end - start, n, k), device=device) * .02).bfloat16()
            wp, sf = quant_mxfp4(src)
            weight[start:end].copy_(wp)
            scales[start:end].copy_(sf)
        return weight, scales

    shapes = ((2 * intermediate, hidden), (hidden, intermediate))
    routed = tuple(routed_weight(n, k) for n, k in shapes)
    shared_fp8_fp8_ptpc_weights = None
    if ptpc_gate_up is not None:
        # Isolate the shared expert and project one channel through both GEMMs.
        ids.fill_(-1)
        x.zero_()
        x[:, 0] = 1
        w1, w2 = (x.new_zeros(shape) for shape in shapes)
        w1[:intermediate, 0], w1[intermediate:, 0] = ptpc_gate_up
        w2[:, 0] = 1
        shared_fp8_fp8_ptpc_weights = tuple(map(quantize_fp8_fp8_ptpc, (w1, w2)))
    elif shared_fp8_fp8_ptpc:
        shared_fp8_fp8_ptpc_weights = tuple(
            quantize_fp8_fp8_ptpc((torch.randn(shape, device=device) * .02).bfloat16()) for shape in shapes)
    return x, ids, weights, routed, shared_fp8_fp8_ptpc_weights


def _compact_scales(routed):
    # Vary the minimum by expert and N128 stripe. W1 packs corresponding
    # 64-row gate and up groups together. Each stripe spans exactly 3 steps.
    for (_, scales), rows in zip(routed, (64, 128)):
        experts, n, groups = scales.shape
        expert = torch.arange(experts, device=scales.device)[:, None, None]
        channel = torch.arange(n, device=scales.device)[None, :, None]
        k = torch.arange(groups, device=scales.device)
        stripe = (channel % (n // 2) if rows == 64 else channel) // rows
        origin = 119 + (expert + stripe) % 3
        scales.copy_(origin + (channel // 8 + k) % 4)


def make_workspace(group, capacity, geometry, *, cases, shared_fp8_fp8_ptpc):
    hidden, intermediate, num_experts, topk = geometry
    return cases.allocate(group, num_experts, capacity, topk, hidden, intermediate,
                          num_shared_experts=int(shared_fp8_fp8_ptpc), shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)


def stage(workspace, x, scales, ids, weights, shared_inputs, *, routed_inputs=None):
    tokens = x.size(0)
    if routed_inputs is None:
        workspace.x[:tokens].copy_(x)
        workspace.x_sf[:tokens].copy_(scales)
        route_ids, route_weights = workspace.topk_idx, workspace.topk_weights
    else:
        # Graphs capture all three external addresses. Mask the workspace routes
        # so a launch that ignores either external route tensor fails the check.
        hidden_states, route_ids, route_weights = routed_inputs
        hidden_states[:tokens].copy_(x)
        workspace.topk_idx[:tokens].fill_(-1)
        workspace.topk_weights[:tokens].zero_()
    route_ids[:tokens].copy_(ids)
    route_weights[:tokens].copy_(weights)
    if shared_inputs is not None:
        workspace.shared_x[:tokens].copy_(shared_inputs[0])
        workspace.shared_x_sf[:tokens].copy_(shared_inputs[1])


def _ab_input(tokens, rank, ranks, geometry, seed, variant, shared):
    hidden, _, experts, topk = geometry
    generator = torch.Generator(device='cuda').manual_seed(seed + variant * 1000003 + rank * 7919)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device='cuda', generator=generator)
    x = x * .5 + (.25 if variant else -.25)
    local = experts // ranks
    # Stress remote returns by routing all slots to rank 0 when it holds at least
    # top-k experts, or across the smallest contiguous prefix of ranks covering top-k.
    pool = local if local >= topk else ((topk + local - 1) // local) * local
    step = 17 if math.gcd(17, pool) == 1 else 1
    row = torch.arange(tokens, device='cuda')[:, None]
    slot = torch.arange(topk, device='cuda')[None, :]
    ids = (row * 17 + slot * step + rank * 3 + variant * 5) % pool
    scores = torch.rand((tokens, topk), device='cuda', generator=generator)
    scores += .1 + .05 * variant
    scores /= scores.sum(-1, keepdim=True)
    return (x, None, ids, scores, quantize_fp8_fp8_ptpc(x) if shared else None)


def _addresses(workspace, output, weights, *inputs):
    tensors = [output, *inputs, workspace.buffer, workspace._peers, workspace._role_meta, workspace._placement,
               workspace.x, workspace.x_sf,
               workspace.topk_idx, workspace.topk_weights, workspace.shared_x, workspace.shared_x_sf,
               *workspace._scratch, *workspace._shared_scratch, *workspace._route_index,
               workspace._tile_ready, workspace._finished_first, workspace._retired,
               workspace._silu_table]
    for pair in weights:
        if pair is not None:
            tensors.extend(t for t in pair if isinstance(t, torch.Tensor))
    return tuple(t.data_ptr() for t in tensors if t is not None)


def _bf16_equal(left, right):
    return torch.equal(left.view(torch.int16), right.view(torch.int16))


def _max_abs_error(left, right):
    return (left.float() - right.float()).abs().amax().item()


class _ABReference(NamedTuple):
    output: torch.Tensor
    slots: torch.Tensor
    shared: torch.Tensor | None


def _ab_reference(ref, dense_ref, inputs, ranks, clamp):
    packed, scales, ids, scores, dense_input = inputs
    tokens = packed.size(0)
    expected = ref(packed, scales, ids, scores, [tokens] * ranks, clamp=clamp)
    shared = None
    if dense_ref is not None:
        # The PTPC reference reuses its output storage across calls.
        shared = dense_ref(tokens, dense_input, clamp=clamp).clone()
        expected = expected + shared
    return _ABReference(expected, ref.slots, shared)


def _ab_matches(workspace, output, expected, slots, shared):
    tokens = output.size(0)
    # Rounding the BF16 sum can hide a change in either component.
    routed_ok = _bf16_equal(_unpack_down_output(workspace._returns[:tokens]), slots)
    shared_ok = shared is None or _bf16_equal(
        _unpack_down_output(workspace._shared_scratch[-1][:tokens]), shared)
    return _bf16_equal(output, expected), routed_ok, shared_ok


def _check_ab_references(group, name, variants, references, workspace, launch, output, scratch, *, routed_inputs=None):
    stable = True
    for inputs, reference in zip(variants, references, strict=True):
        for _ in range(EAGER_REPEATS_PER_VARIANT):
            stage(workspace, *inputs, routed_inputs=routed_inputs)
            _poison_outputs(output, *scratch)
            launch()
            stable &= all(_ab_matches(workspace, output, *reference))

    # Exact replay checks only need distinct, finite references on every rank.
    separation = _max_abs_error(references[0].output, references[1].output)
    ready = torch.tensor([stable, separation if math.isfinite(separation) else 0.], dtype=torch.float64, device='cpu')
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
    if not ready[0]:
        raise AssertionError(f'Eager output or component differs from the {name} reference')
    if not ready[1]:
        raise AssertionError(f'Expected distinct, finite {name} A/B references on every rank')
    return float(ready[1])


def _cosine(left, right):
    if torch.equal(left, right):
        return 1.
    left, right = (x.flatten().cpu().double() for x in (left, right))
    norm = left.norm() * right.norm()
    return float((left.dot(right) / norm).clamp(-1., 1.)) if norm else 0.


def _mega_routes_match(mega, ids, weights):
    # IDs have already been normalized to -1. MegaMoE also zeros masked weights.
    tokens = len(ids)
    return (torch.equal(mega.topk_idx[:tokens], ids) and
            torch.equal(mega.topk_weights[:tokens], weights.masked_fill(ids < 0, 0.)))


def _prepare_mega(actual, hidden_states, ids, weights, mega, mega_weights, clamp, *,
                  cases, baseline_shared, shared_inputs):
    import deep_gemm

    tokens = actual.size(0)
    mega_output = torch.empty_like(actual, memory_format=torch.contiguous_format)

    decode_mega = cases.mega_decode(deep_gemm)

    # Preserve both summands. BF16 rounding can mask a wrong component.
    mega_routed = torch.empty_like(mega_output) if baseline_shared is not None else mega_output

    def run_mega():
        deep_gemm.mega_moe_pre_dispatch(hidden_states[:tokens], ids[:tokens], weights[:tokens],
                                        mega.x, mega.x_sf, mega.topk_idx, mega.topk_weights,
                                        num_tokens=tokens, **cases.MEGA_OPTIONS)
        decode_mega(mega_routed, *mega_weights, mega, activation_clamp=clamp)

    scratch = ()
    if baseline_shared is not None:
        run_mega = baseline_shared.bind(run_mega, mega_routed, shared_inputs, clamp, out=mega_output)
        scratch = (mega_routed, baseline_shared.gate_up[:tokens], baseline_shared.output[:tokens])
    return run_mega, (mega_output, *scratch)


class _DecodeChecks:
    """Compare the same launch on both arms before either output is reused."""

    def __init__(self):
        self.matches = defaultdict(list)
        self.errors = defaultdict(list)
        self.cosines = defaultdict(list)
        self.first = {}
        self.launches = defaultdict(list)

    def compare(self, left, right, bit_key, error_key, cosine_key=None):
        # Absolute error alone cannot distinguish the two BF16 zeros.
        equal = (left.view(torch.int16) == right.view(torch.int16)).all()
        self.matches[bit_key].append(equal)
        x, y = left.float(), right.float()
        error = (x - y).abs().amax() if x.numel() else x.new_zeros(())
        self.errors[error_key].append(error)
        if cosine_key:
            # Keep comparisons on the launch stream. Equal zero rows have cosine 1.
            cosine = torch.nn.functional.cosine_similarity(
                x.flatten(), y.flatten(), dim=0, eps=torch.finfo(x.dtype).tiny) if x.numel() else error
            self.cosines[cosine_key].append(torch.where(error == 0, 1., cosine))
        return equal & torch.isfinite(error)

    def record(self, arm, output, valid, label):
        finite = torch.isfinite(output).all()
        self.launches[arm].append((label, torch.stack((valid & finite, finite))))
        if label is not None:
            bits = output.view(torch.int16)
            if arm not in self.first:
                self.first[arm] = bits.clone()
            self.matches[arm + '_repeat_exact'].append((bits == self.first[arm]).all())

    def finish(self, group, sp_ok):
        result = {}
        # Only scalar checks survive a replay, apart from each arm's first output.
        for values, reduce, op in ((self.errors, torch.amax, dist.ReduceOp.MAX),
                                   (self.cosines, torch.amin, dist.ReduceOp.MIN)):
            if values:
                local = reduce(torch.stack([torch.stack(v) for v in values.values()]).cpu(), dim=1)
                # Gloo's min/max need an ordered sentinel for a NaN on just one rank.
                local[local.isnan()] = math.inf if op == dist.ReduceOp.MAX else -math.inf
                dist.all_reduce(local, op=op, group=group)
                result.update(zip(values, local.tolist()))
        flags = torch.stack([torch.stack(v) for v in self.matches.values()]).cpu().all(1).int()
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group)
        result.update(zip(self.matches, flags.bool().tolist()))
        for arm, launches in self.launches.items():
            labels, checks = zip(*launches)
            local = torch.stack(checks).int().cpu()
            per_rank = [torch.empty_like(local) for _ in range(group.size())]
            dist.all_gather(per_rank, local, group=group)
            valid, finite = torch.stack(per_rank).bool().unbind(-1)
            result['finite_ranks' if arm == 'sp' else 'mega_finite_ranks'] = int(finite.all(1).sum())
            if arm == 'sp':
                sp_ok &= bool(valid[group.rank()].all())
            if labels[0] is not None and not valid.all():
                result[arm + '_failed_launches'] = {
                    r: [label for label, ok in zip(labels, row.tolist()) if not ok]
                    for r, row in enumerate(valid) if not row.all()}
        return result, sp_ok


def _mega_passed(result, ranks, shared, *, check_repeats):
    return (result['mega_finite_ranks'] == ranks and result['mega_ref_bitwise'] and result['sp_mega_bitwise']
            and (not shared or (result['mega_routed_ref_bitwise'] and result['ptpc_ref_bitwise']
                                and result['sp_ptpc_bitwise']))
            and (not check_repeats or (result['mega_repeat_exact'] and 'mega_failed_launches' not in result)))


def _decode_cases(args, ranks, runner_name):
    """Return (category, per-rank token vector) in the runner's order."""
    def uniform(csv):
        return [(int(t),) * ranks for t in csv.split(',') if t]

    def asymmetric(csv):
        return [tuple(map(int, row.split(','))) for row in csv.split(';') if row]

    selected = args.test_categories or args.case_category
    labels = selected.split(',') if selected != 'all' else ['default', 'boundary', 'asymmetric']
    if not labels or set(labels) - {'default', 'boundary', 'asymmetric'}:
        raise ValueError('expected default, boundary or asymmetric test categories')
    if args.per_rank_tokens_list:
        cases = [('asymmetric', v) for v in asymmetric(args.per_rank_tokens_list)]
    elif args.tokens is not None or args.num_tokens_per_rank_list:
        counts = args.tokens or [int(t) for t in args.num_tokens_per_rank_list.split(',')]
        label = 'boundary' if labels == ['boundary'] else 'default'
        cases = [(label, (t,) * ranks) for t in counts]
    else:
        plan = args.case_plan
        if plan is None:
            # Reuse the runner's exact plan for direct torchrun launches.
            runner = Path(__file__).resolve().parents[1] / 'scripts' / runner_name
            plan = subprocess.check_output(
                ['bash', str(runner), '--print-case-plan', str(ranks)], text=True).splitlines()
        default, boundary, uneven = plan
        plans = {'default': uniform(default), 'boundary': uniform(boundary),
                 'asymmetric': asymmetric(uneven)}
        # Limit built-in plans only. Explicit token requests must fit as given.
        cases = [(label, v) for label, vectors in plans.items() if label in labels for v in vectors
                 if args.capacity is None or max(v) <= args.capacity]
    if not cases or any(len(v) != ranks or min(v) < 0 for _, v in cases):
        raise ValueError('expected one nonnegative token count per rank in every case')
    return cases


def _check_decode_errors(decode, y, weights, workspace, stats):
    """A scalar conversion or a tensor repr would synchronize during capture."""
    oversized = y.new_empty((workspace.num_max_tokens_per_rank + 1, y.size(1)))
    scale_group = torch.tensor(32, device=y.device)
    clamp = torch.tensor(10., device=y.device)
    # Use one row even if the first case is empty on this rank.
    h, k = y.size(1), workspace.topk_idx.size(1)
    output = y.new_empty((1, h))
    ids, scores = workspace.topk_idx[:1], workspace.topk_weights[:1]
    x_off, sf_off, ids_off = workspace._offsets[:3]
    tail = x_off + workspace.x[:1].nbytes - 8

    def row(offset, dtype, width):
        return workspace.buffer[offset:offset + width * dtype.itemsize].view(dtype).view(1, width)

    aliases = (
        (output, (row(x_off, y.dtype, h), ids, scores)),
        (output, (output, row(tail, ids.dtype, k), scores)),
        (output, (output, ids, row(sf_off, scores.dtype, k))),
        (output, (output, output.view(ids.dtype)[:, :k], scores)),
        (output, (output, ids, output.view(scores.dtype)[:, :k])),
        (row(ids_off, y.dtype, h), None),
    )
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        y.zero_()
        for dest, inputs in aliases:
            try:
                decode(dest, *weights, workspace, routed_inputs=inputs)
            except ValueError as exc:
                if 'overlap' not in str(exc):
                    raise
            else:
                raise AssertionError('Decode accepted overlapping storage')
        if workspace.num_max_tokens_per_rank >= 2:
            # Adjacent views of the same storage are legal. Capture only.
            adjacent = row(tail + 8, ids.dtype, k)
            decode(output, *weights, workspace, routed_inputs=(output, adjacent, scores))
        for kwargs in (dict(y=torch._neg_view(y)), dict(cumulative_local_expert_recv_stats=torch._neg_view(stats)),
                       dict(y=oversized), dict(activation_clamp=clamp), dict(activation_clamp=1e39),
                       dict(recipe=(1, 1)), dict(recipe=(1, 1, scale_group))):
            name = next(iter(kwargs))
            output = kwargs.pop('y', y)
            try:
                decode(output, *weights, workspace, **kwargs)
            except (TypeError, ValueError) as exc:
                if 'tensor(' in str(exc):
                    raise AssertionError('Decode error printed tensor data') from exc
            else:
                raise AssertionError(f'Decode accepted invalid {name}')


def _sp_scratch(workspace, tokens, *, prepacked=False):
    # Even a rank with no local tokens can receive a full ring. Cover both
    # routed activation/scale pairs, leaving descriptors and counters alone.
    x, sf, _, _, mid, mid_sf = workspace._scratch
    # Poison every destination on every launch, including zero-token ranks.
    packed = () if prepacked else (workspace.x.view(torch.uint8), workspace.x_sf.view(torch.uint8))
    return (*packed, x, sf, mid, mid_sf, workspace._returns[:tokens], *(t[:tokens] for t in workspace._shared_scratch))


def _poison_outputs(*outputs):
    # 0xff is NaN in E4M3 and UE8M0, and two -6 values in packed E2M1.
    for output in outputs:
        output.fill_(0xff if output.dtype == torch.uint8 else float('nan'))


def _exercise_decode(arms, observe, repeats, group, caller):
    def execute(steps, mode):
        for i in range(repeats):
            for fn, buffers in steps:
                _poison_outputs(*buffers)
                fn()
            observe(f'{mode}[{i}]')

    if caller is not None:
        caller.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(caller):
        execute(arms, 'eager')
    torch.cuda.synchronize()
    dist.barrier(group)
    # Capture each operator independently. Compare corresponding replays
    # before the next iteration overwrites either arm's outputs.
    replays = []
    for step, buffers in arms:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=caller):
            step()
        replays.append((graph.replay, buffers))
    execute(replays, 'graph')


def _report_json(report, *, indent=None):
    # Preserve the failure verdict and emit null for undefined numeric metrics.
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value

    return json.dumps(clean(report), indent=indent, allow_nan=False)


def check(args, group, *, cases, shared_fp8_fp8_ptpc, readiness=False, scale_spans=None,
          ptpc_gate_up=None, expert_rows=None, geometry=None):
    import deep_gemm

    rank, ranks = group.rank(), group.size()
    calls = args.calls_per_case if readiness else 1
    suite = not readiness
    if suite:
        vectors = [v for _, v in args.cases]
    else:
        vectors = [(t,) * ranks for t in args.tokens]
    has_asymmetric = suite and any(k == 'asymmetric' for k, _ in args.cases)
    if args.asymmetric and not has_asymmetric:
        vectors += [tuple((rank + 1) % (args.capacity + 1) for rank in range(ranks)),
                    (args.capacity,) + (0,) * (ranks - 1)]
        if readiness and not shared_fp8_fp8_ptpc and ranks > 1:
            vectors.append((min(8, args.capacity),) + (0,) * (ranks - 1))
    # A small local batch selects a narrow grid on rank 0. Concentrate
    # remote routes there to force slot reuse at the default capacity.
    wrap_case = None
    if (has_asymmetric and shared_fp8_fp8_ptpc and not args.per_rank_tokens_list
            and ranks in (8, 16) and args.capacity >= 16):
        wrap_case = len(vectors)
        vectors.append((16,) + (max(args.tokens),) * (ranks - 1))
    plan = [(i, False) for i in range(len(vectors))]
    if suite:
        # Repeat a live boundary case with prepacked input on the same workspace.
        for i, (category, counts) in enumerate(args.cases):
            if category == 'boundary' and any(counts):
                plan.insert(i + 1, (i, True))
                break
    if any(t < 0 or t > args.capacity for vector in vectors for t in vector):
        raise ValueError('every token count must fit capacity')
    geometry = geometry or MODEL_PRESETS[args.model]
    hidden, intermediate, num_experts, topk = geometry
    x, ids, weights, routed, shared_fp8_fp8_ptpc_weights = workload(
        rank, ranks, args.capacity, geometry, shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc,
        skew=args.skew, ptpc_gate_up=ptpc_gate_up)
    if scale_spans is not None:
        if scale_spans == (26, 26):
            for _, sf in routed:
                sf.random_(97, 124)
                sf[..., 0], sf[..., 1] = 97, 123
        else:
            _compact_scales(routed)
            for (_, sf), span in zip(routed, scale_spans):
                if span == 4:
                    # Only the first stripe crosses the compact format's limit.
                    sf[0, 0, 0] = 123
    if expert_rows is not None:
        # Pair ranks across the two halves of the group and preserve exact counts on replay.
        peer = (rank + ranks // 2) % ranks
        local = num_experts // ranks
        ids.fill_(-1)
        for slot, rows in enumerate(expert_rows[peer % 2]):
            ids[:rows, slot] = peer * local + slot
        target = torch.zeros(local, dtype=torch.int32, device=ids.device)
        target[:topk] = target.new_tensor(expert_rows[rank % 2])
    elif args.mask:
        ids[::2, 0] = -1
        ids[::3, min(1, topk - 1)] = num_experts
        weights[::2, min(2, topk - 1)] = 0
    decode_routed, transform = cases.decode, cases.transform
    packed, scales = cases.quantize(x)
    shared_inputs = quantize_fp8_fp8_ptpc(x) if shared_fp8_fp8_ptpc else None
    ref = cases.ReferenceMoE(deep_gemm, *routed[0], *routed[1], rank, ranks)
    shared_ref = (FP8FP8PTPCSharedExpert(deep_gemm, *shared_fp8_fp8_ptpc_weights, args.capacity)
                  if shared_fp8_fp8_ptpc else None)
    mega = baseline_shared = None
    if args.compare_mega:
        if shared_fp8_fp8_ptpc:
            baseline_shared = ParallelPTPCSharedExpert(deep_gemm, *shared_fp8_fp8_ptpc_weights, args.capacity)
        mega = deep_gemm.get_symm_buffer_for_mega_moe(group, num_experts, args.capacity, topk, hidden, intermediate,
                                                     **cases.MEGA_OPTIONS)
        mega_weights = cases.mega_transform(deep_gemm)(*routed)
        # Both paths ignore invalid routes. MegaMoE uses -1 for masked slots.
        mega_ids = ids.masked_fill((ids < 0) | (ids >= num_experts), -1)
    packed_routed_weights = transform(*routed)
    if scale_spans is not None:
        for layer, (pair, span) in enumerate(zip(packed_routed_weights, scale_spans), 1):
            if not cases.scale_layout_matches(pair, span):
                raise AssertionError(f'{cases.PRECISION} W{layer} unexpected layout for scale span {span}')
    shared_w1, shared_w2 = (transform(*shared_fp8_fp8_ptpc_weights)
                            if shared_fp8_fp8_ptpc else (None, None))
    workspace = make_workspace(group, args.capacity, geometry, cases=cases,
                               shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)
    external = tuple(torch.empty_like(t) for t in (x, ids, weights))
    inputs = (x, packed, scales, ids, weights, shared_inputs)
    alternate = None
    if args.replays > 1:
        flipped_shared = None
        if shared_fp8_fp8_ptpc:
            fp8, sf = shared_inputs
            flipped_shared = fp8.view(torch.uint8).flip(0).view(torch.float8_e4m3fn), sf.flip(0)
        alternate_ids = ids if expert_rows is not None else ids.flip(0)
        alternate = (x.flip(0), packed.view(torch.uint8).flip(0).view(packed.dtype), scales.flip(0),
                     alternate_ids, weights.flip(0), flipped_shared)
        if mega is not None:
            mega_alternate = alternate_ids if expert_rows is not None else mega_ids.flip(0)

    out_storage = torch.empty(x.numel() + 2, dtype=x.dtype, device=x.device)
    # Keep the final destination poisoned without inserting work between graph calls.
    prior_output = torch.empty_like(x) if calls > 1 and args.mode == 'graph' else None
    stats = torch.zeros(num_experts // ranks, dtype=torch.int32, device=x.device)
    graphs = {}
    try:
        results = []
        for index, (case_index, prepacked) in enumerate(plan * args.replays):
            counts = vectors[case_index]
            if index % len(plan) == 0:
                use_alternate = index // len(plan) % 2
                x, packed, scales, ids, weights, shared_inputs = alternate if use_alternate else inputs
                if mega is not None:
                    mega_topk = mega_alternate if use_alternate else mega_ids
            if case_index == wrap_case:
                # Only the routing changes. Preserve masked slots and the next replay's inputs.
                local_ids = torch.arange(topk, device=ids.device)
                ids = torch.where((ids >= 0) & (ids < num_experts), local_ids, ids)
                if mega is not None:
                    mega_topk = ids.masked_fill((ids < 0) | (ids >= num_experts), -1)
            tokens, bound = counts[rank], max(counts)
            routed_inputs = None if prepacked else external
            if prepacked:
                # A stale BF16 pointer must not reproduce the preceding call.
                external[0].zero_()
            stage(workspace, x if routed_inputs else packed, scales, ids, weights,
                  shared_inputs, routed_inputs=routed_inputs)
            # Exercise both the vector store and an offset contiguous output.
            offset = tokens % 2
            actual = out_storage[offset:offset + tokens * hidden].view(tokens, hidden)
            scratch = _sp_scratch(workspace, tokens, prepacked=prepacked)
            out_storage.fill_(float('nan'))
            expected_stats = stats.clone()
            routed_expected = ref(packed[:bound], scales[:bound], ids[:bound], weights[:bound],
                                  counts, clamp=args.clamp)
            shared_expected = shared_ref(tokens, shared_inputs, clamp=args.clamp) if shared_fp8_fp8_ptpc else None
            expected = routed_expected + shared_expected if shared_fp8_fp8_ptpc else routed_expected
            valid_slots = (ids[:tokens] >= 0) & (ids[:tokens] < num_experts)
            metrics = _DecodeChecks()
            paired = mega is not None
            if paired:
                mega_step, mega_buffers = _prepare_mega(
                    actual, x, mega_topk, weights, mega, mega_weights, args.clamp,
                    cases=cases, baseline_shared=baseline_shared, shared_inputs=shared_inputs)
                mega_output = mega_buffers[0]
                if shared_fp8_fp8_ptpc:
                    _, mega_routed, _, ptpc_output = mega_buffers

            def observe(label):
                # Invalid slots have no producer. The reference leaves them zero.
                returns = _unpack_down_output(workspace._returns[:tokens])
                returns = returns.masked_fill(~valid_slots.unsqueeze(-1), 0.)
                valid = metrics.compare(returns, ref.slots, 'routed_exact', 'sp_routed_max_abs')
                valid &= metrics.compare(actual, expected, 'exact', 'max_abs', 'sp_ref_cosine' if paired else None)
                if shared_fp8_fp8_ptpc:
                    shared = _unpack_down_output(workspace._shared_scratch[-1][:tokens])
                    valid &= metrics.compare(shared, shared_expected, 'shared_exact', 'sp_shared_max_abs')
                # Accuracy observes each launch. Readiness can group consecutive calls.
                expected_stats.add_(ref.counts if expert_rows is None else target, alpha=calls)
                stats_match = (stats == expected_stats).all()
                metrics.matches['stats'].append(stats_match)
                valid &= stats_match
                if routed_inputs:
                    for dst, src in ((workspace.x, packed), (workspace.x_sf, scales)):
                        raw = dst.view(torch.uint8)
                        valid &= (raw[:tokens] == src[:tokens].view(torch.uint8)).all()
                        valid &= (raw[tokens:] == 0xff).all()
                if args.debug and not valid:
                    differences = (returns.view(torch.int16) != ref.slots.view(torch.int16)).any(dim=-1)
                    print(f'rank={rank} launch={label} scatter_mismatches={differences.nonzero().tolist()} '
                          f'stats_match={bool(stats_match)}', flush=True)
                metrics.record('sp', actual, valid, label)
                if not paired:
                    return
                valid = metrics.compare(mega_output, expected, 'mega_ref_bitwise', 'mega_ref_max_abs', 'mega_ref_cosine')
                metrics.compare(actual, mega_output, 'sp_mega_bitwise', 'sp_mega_max_abs', 'sp_mega_cosine')
                if shared_fp8_fp8_ptpc:
                    valid &= metrics.compare(mega_routed, routed_expected, 'mega_routed_ref_bitwise',
                                             'mega_routed_ref_max_abs')
                    valid &= metrics.compare(ptpc_output, shared_expected, 'ptpc_ref_bitwise',
                                             'ptpc_ref_max_abs', 'ptpc_ref_cosine')
                    metrics.compare(shared, ptpc_output, 'sp_ptpc_bitwise', 'sp_ptpc_max_abs', 'sp_ptpc_cosine')
                metrics.record('mega', mega_output, valid, label)

            routed_args = {}
            if routed_inputs:
                routed_args['routed_inputs'] = tuple(t[:tokens] for t in routed_inputs)

            def step(y=actual):
                decode_routed(
                    y, *packed_routed_weights, workspace, stats, activation_clamp=args.clamp,
                    shared_l1_weights=shared_w1, shared_l2_weights=shared_w2, **routed_args)

            if suite:
                # Force stream-pool collisions in eager execution and graph capture.
                caller = None
                if index == 0:
                    _check_decode_errors(decode_routed, actual, packed_routed_weights, workspace, stats)
                    caller = workspace._pipeline[0]
                elif index == 1 and shared_fp8_fp8_ptpc:
                    caller = workspace._shared_pipeline[0]
                arms = [(step, (actual, *scratch))]
                if paired:
                    arms.append((mega_step, mega_buffers))
                _exercise_decode(arms, observe, args.sp_replays, group, caller)
            elif args.mode == 'graph':
                if counts not in graphs:
                    step()
                    torch.cuda.synchronize()
                    stats.copy_(expected_stats)
                    dist.barrier(group)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(calls - 1):
                            step(prior_output[:tokens])
                        step()
                    graphs[counts] = graph
                _poison_outputs(actual, *scratch)
                graphs[counts].replay()
            else:
                if args.debug:
                    torch.cuda.synchronize()
                for _ in range(calls):
                    _poison_outputs(actual, *scratch)
                    step()
                if args.debug:
                    torch.cuda.synchronize()

            # Readiness checks the final output after the requested consecutive calls.
            if not suite:
                if paired:
                    _poison_outputs(*mega_buffers)
                    mega_step()
                observe(None)
            if paired:
                same = (cases.activation_matches(mega, packed[:tokens], scales[:tokens]) and
                        _mega_routes_match(mega, mega_topk[:tokens], weights[:tokens]))
                match = torch.tensor(int(same), dtype=torch.int32, device='cpu')
                dist.all_reduce(match, op=dist.ReduceOp.MIN, group=group)
                if not match.item():
                    raise AssertionError(f'{cases.PRECISION} staged input or route differs from MegaMoE')
            output_guard = (bool(torch.isnan(out_storage[:offset]).all())
                            and bool(torch.isnan(out_storage[offset + actual.numel():]).all()))
            shared_inputs_match = not shared_fp8_fp8_ptpc or (
                torch.equal(workspace.shared_x.view(torch.uint8), shared_inputs[0].view(torch.uint8))
                and torch.equal(workspace.shared_x_sf, shared_inputs[1])
            )
            packed_match = routed_inputs is not None or (
                torch.equal(workspace.x.view(torch.uint8), packed.view(torch.uint8))
                and torch.equal(workspace.x_sf, scales))
            route_ids, route_weights = routed_inputs[1:] if routed_inputs else (workspace.topk_idx, workspace.topk_weights)
            inputs_match = (packed_match and torch.equal(route_ids, ids) and torch.equal(route_weights, weights)
                            and (not routed_inputs or torch.equal(routed_inputs[0], x)) and shared_inputs_match)
            result, sp_ok = metrics.finish(group, output_guard and inputs_match)
            counts_ok = torch.tensor([sp_ok, output_guard], dtype=torch.int32, device='cpu')
            dist.all_reduce(counts_ok, op=dist.ReduceOp.SUM, group=group)
            result.update(tokens=counts, sp_rank_passes=int(counts_ok[0]), output_guard=int(counts_ok[1]) == ranks,
                          passed=int(counts_ok[0]) == ranks and result.get('sp_repeat_exact', True))
            result['input_mode'] = 'prepacked' if prepacked else 'bf16'
            if suite:
                if scale_spans is not None:
                    result['w1_scale_span'], result['w2_scale_span'] = scale_spans
                if ptpc_gate_up is not None:
                    result.update(ptpc_gate_up=ptpc_gate_up, activation_clamp=args.clamp)
                if case_index == wrap_case:
                    result['routing'] = 'rank0'
                if expert_rows is not None:
                    result.update(routing='expert_rows', expert_rows=expert_rows)
                category = args.cases[case_index][0] if case_index < len(args.cases) else 'asymmetric'
                baseline = 'independent' if mega is None else ('mega_moe_ptpc' if shared_fp8_fp8_ptpc else 'mega_moe')
                result.update(case_category=category, num_experts=num_experts, baseline=baseline,
                              eager_repeats=args.sp_replays, graph_repeats=args.sp_replays)
            if paired:
                result['mega_input_exact'] = True
                if shared_fp8_fp8_ptpc:
                    result['baseline_shared_execution'] = 'parallel_streams'
                    # Final residuals are diagnostic only. BF16 addition is not invertible.
                    residuals = torch.tensor([
                        _cosine(mega_output.float() - mega_routed.float(), shared_expected),
                        _cosine(actual.float() - routed_expected.float(), shared_expected),
                    ], dtype=torch.float64, device='cpu')
                    dist.all_reduce(residuals, op=dist.ReduceOp.MIN, group=group)
                    result['mega_shared_residual_cosine'], result['sp_shared_residual_cosine'] = residuals.tolist()
                result['passed'] &= _mega_passed(result, ranks, shared_fp8_fp8_ptpc,
                                                  check_repeats=suite)
            results.append(result)
            if rank == 0:
                print(_report_json(result), flush=True)
        return results
    finally:
        graphs.clear()
        workspace.destroy()
        if mega is not None:
            torch.cuda.synchronize()
            mega.destroy()


def main(*, cases, shared_fp8_fp8_ptpc=False, check_alternating=None):
    readiness = check_alternating is not None
    precision = cases.PRECISION.upper()
    variant = 'fused SE' if shared_fp8_fp8_ptpc else 'routed'
    if readiness:
        description = f'{precision} {variant} readiness with alternating inputs and workspace reuse.'
    else:
        reference = 'grouped GEMM and PTPC GEMM' if shared_fp8_fp8_ptpc else 'grouped GEMM'
        description = f'{precision} {variant} accuracy against {reference}.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--model', choices=MODEL_PRESETS, default='dsv4.1-flash')
    suite = not readiness
    parser.add_argument('--capacity', '--num-max-tokens-per-rank', type=int, default=None)
    parser.add_argument('--tokens', type=int, nargs='+', default=None)
    if suite:
        parser.add_argument('--case-plan', nargs=3, help=argparse.SUPPRESS)
        parser.add_argument('--test-categories', help='Comma-separated default,boundary,asymmetric')
        parser.add_argument('--case-category', choices=('all', 'default', 'boundary', 'asymmetric'), default='all')
        parser.add_argument('--num-tokens-per-rank-list', help='Comma-separated uniform token counts')
        parser.add_argument('--per-rank-tokens-list', help='Semicolon-separated vectors of comma-separated counts')
        parser.add_argument('--sp-replays', type=int, default=5)
        parser.add_argument('--asymmetric', action='store_true')
        parser.add_argument('--mask', action='store_true')
        parser.add_argument('--side-stream', action='store_true')
    parser.add_argument('--clamp', type=parse_clamp, default=10.0)
    parser.add_argument('--skew', action='store_true')
    if readiness:
        parser.add_argument('--mode', choices=('graph', 'eager'), default='graph')
        parser.add_argument('--calls-per-case', type=int, default=1,
                            help='Consecutive decode calls before checking the output and receive counts.')
    parser.add_argument('--debug', action='store_true', help='Print diagnostics for accuracy and variable-length readiness tests.')
    replay_flags = ('--replays', '--steps') if readiness else ('--replays',)
    parser.add_argument(*replay_flags, type=int, default=1, help='Repeat the cases with alternating input payloads.')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--compare-mega', action='store_true', default=suite,
                            help='Also compare against DeepGEMM MegaMoE (default for accuracy tests).')
    if suite:
        comparison.add_argument('--sp-only', action='store_false', dest='compare_mega',
                                help='Check SP MoE against the independent quantized reference only.')
    parser.add_argument('--output-json', type=Path)
    if readiness:
        parser.add_argument('--num-tokens', type=int,
                            help='Run the fixed-address A/B test with this many tokens per rank')
        parser.add_argument('--seed', type=int, help='Input seed for the fixed-address A/B test.')
        parser.add_argument('--num-processes', type=int, help='Expected total number of torchrun ranks')
        parser.set_defaults(asymmetric=True, mask=True, side_stream=True, replays=None)
    args = parser.parse_args()
    world = int(os.environ.get('WORLD_SIZE', 0))
    cases.validate_world(parser, world)
    alternating = getattr(args, 'num_tokens', None) is not None
    if readiness:
        if args.replays is None:
            args.replays = 200 if alternating else 20
        if alternating:
            if torch.tensor(args.clamp, dtype=torch.float32, device='cpu').item() == 0:
                parser.error('--num-tokens requires a positive --clamp after FP32 conversion')
            if args.debug:
                parser.error('--debug is unavailable for fixed-address A/B tests')
            if args.seed is None:
                args.seed = 20261010
            if args.capacity is None:
                args.capacity = max(DEFAULT_TOKENS[-1], args.num_tokens)
            if (args.tokens is not None or args.calls_per_case != 1 or args.skew or args.compare_mega
                    or not 1 <= args.num_tokens <= args.capacity <= 256):
                parser.error('--num-tokens requires 1..capacity tokens, capacity <= 256 and one SP MoE call per replay')
            args.tokens = [args.num_tokens]
        elif args.seed is not None:
            parser.error('--seed requires --num-tokens')
        if alternating and cases.PRECISION == 'w4a4':
            # Fixed-address stripe checks need the actual dispatch grid size.
            os.environ['SP_MOE_VERIFY_MASK'] = '1'
        else:
            os.environ.setdefault('SP_MOE_VERIFY_MASK', '1')
        if args.tokens is None:
            args.tokens = [t for t in FLASH41_READINESS_TOKENS if args.capacity is None or t <= args.capacity]
        if args.calls_per_case < 1:
            parser.error('expected positive calls per case')
    if suite:
        if args.sp_replays < 1:
            parser.error('expected positive replays')
        explicit_counts = args.tokens or args.num_tokens_per_rank_list or args.per_rank_tokens_list
        requested_capacity = args.capacity
        try:
            args.cases = _decode_cases(args, world, cases.RUNNER)
        except ValueError as exc:
            parser.error(str(exc))
        if args.capacity is None and not explicit_counts:
            args.capacity = DEFAULT_TOKENS[-1]
        args.tokens = [max(v) for _, v in args.cases]
    if not args.tokens or min(args.tokens) < 0:
        parser.error('expected nonnegative token counts')
    if args.capacity is None:
        args.capacity = max(1, max(args.tokens))
    if args.capacity < 1 or max(args.tokens) > args.capacity or args.replays < 1:
        parser.error('expected positive capacity covering all token counts and positive replays')
    if readiness:
        if world < 1 or 'LOCAL_RANK' not in os.environ or args.num_processes not in (None, world):
            parser.error('readiness requires a matching torchrun world size')
        _, _, experts, topk = MODEL_PRESETS[args.model]
        if alternating and (experts % world or experts < topk):
            parser.error('A/B routing needs evenly distributed experts and at least top-k total experts')
    group = init_dist()
    try:
        if group.size() != world or group.rank() != int(os.environ['RANK']):
            raise RuntimeError('process group does not match torchrun')
        stream = torch.cuda.Stream() if args.side_stream else torch.cuda.current_stream()
        with torch.cuda.stream(stream):
            if alternating:
                report = check_alternating(args, group, shared_fp8_fp8_ptpc)
                if group.rank() == 0:
                    if args.output_json:
                        args.output_json.parent.mkdir(parents=True, exist_ok=True)
                        args.output_json.write_text(_report_json(report, indent=2) + '\n')
                    print(_report_json({k: v for k, v in report.items() if k != 'results'}))
                return
            results = check(args, group, cases=cases,
                            shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc, readiness=readiness)
            if suite and not explicit_counts and any(k == 'boundary' for k, _ in args.cases):
                boundary = argparse.Namespace(**vars(args))
                boundary.cases = [('boundary', (min(16, args.capacity),) * world)]
                boundary.asymmetric = False
                geometry = MODEL_PRESETS[args.model]
                if cases.PRECISION == 'w4a8':
                    cases.check_scale_bounds()
                    tiles = cases.tile_boundaries(geometry, world)
                else:
                    tiles = cases.tile_boundaries(geometry, world, shared_fp8_fp8_ptpc)
                for skew, vectors, options in tiles:
                    if requested_capacity is not None:
                        vectors = [v for v in vectors if max(v) <= requested_capacity]
                        if not vectors:
                            continue
                    tile = argparse.Namespace(**vars(boundary))
                    tile.cases = [('boundary', v) for v in vectors]
                    tile.capacity = requested_capacity or max(map(max, vectors))
                    tile.skew = args.skew or skew
                    tile.mask = args.mask and not skew
                    results.extend(check(tile, group, cases=cases, shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc,
                                         **options))
                # Cross the 3/4-step boundary independently and exercise the W4A8 limit.
                for spans in SCALE_SPANS:
                    results.extend(check(boundary, group, cases=cases, shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc,
                                         scale_spans=spans))
                if shared_fp8_fp8_ptpc:
                    # A large up value exposes the sigmoid tail at BF16 gate = -89.
                    for clamp in (10., 2. ** 90, None):
                        boundary.clamp = clamp
                        results.extend(check(boundary, group, cases=cases, shared_fp8_fp8_ptpc=True,
                                             ptpc_gate_up=(-89., 2. ** 90)))
        all_pass = all(row['passed'] for row in results)
        if args.output_json and group.rank() == 0:
            report = (dict(model=args.model, shared_expert=shared_fp8_fp8_ptpc, ranks=group.size(),
                           routed_precision=cases.PRECISION,
                           readiness_mode=args.mode, readiness_steps=args.replays,
                           checked_cases_per_rank=len(results), all_pass=all_pass, results=results)
                      if readiness else results)
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(_report_json(report, indent=2) + '\n')
        if not all_pass:
            raise SystemExit(1)
    finally:
        dist.destroy_process_group()
