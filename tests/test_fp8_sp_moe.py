"""Accuracy, bit-exactness, ring-wrap, and CUDAGraph A/B tests for W8A8 SP-MoE (PTPC & Blockwise)."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist

from sp_moe import (
    fp8_fp8_sp_moe,
    get_symm_buffer_for_fp8_sp_moe,
    transform_weights_for_fp8_sp_moe,
)
from sp_moe.layout.fp8_sp_moe import normalize_quantization
from tests.common import MODEL_PRESETS, init_dist, parse_clamp
from tests.fp8_sp_moe_cases import (
    FP8GroupedReference,
    FP8SharedReference,
    make_parallel_se,
    make_w8a8_workload,
    quantize_routed_input,
    quantize_shared_input,
)


def _poison(*tensors):
    for t in tensors:
        if t is None:
            continue
        t.fill_(0xff if t.dtype == torch.uint8 else float('nan'))


def _sp_scratch(workspace, tokens, prepacked=False):
    bufs = [t for t in workspace._scratch if t is not None]
    bufs = [bufs[0], bufs[1], *bufs[4:]]  # grouped_x, grouped_sf, [mid_act], mid, mid_sf
    if not prepacked:
        bufs = [workspace.x.view(torch.uint8), workspace.x_sf.view(torch.uint8), *bufs]
    bufs.append(workspace._returns[:tokens])
    for idx, t in enumerate(workspace._shared_scratch):
        if t is None:
            continue
        bufs.append(t[:, :tokens] if (workspace._shared_blockwise and idx == 2) else t[:tokens])
    return tuple(bufs)


def _check_fp8_decode_errors(y, weights, workspace, stats, shared_w):
    """Validate CUDAGraph-safe argument & storage-overlap error checks (zero host sync)."""
    oversized = y.new_empty((workspace.num_max_tokens_per_rank + 1, y.size(1)))
    clamp = torch.tensor(10., device=y.device)
    h, k = y.size(1), workspace.topk_idx.size(1)
    output = y.new_empty((1, h))
    ids, scores = workspace.topk_idx[:1], workspace.topk_weights[:1]
    x_off, sf_off, ids_off, _, ret_off = workspace._offsets[:5]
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
        (row(x_off, y.dtype, h), None),
        (row(sf_off, y.dtype, h), None),
        (row(ret_off, y.dtype, h), None),
        (row(x_off, y.dtype, h), (output, ids, scores)),
        (row(sf_off, y.dtype, h), (output, ids, scores)),
        (row(ret_off, y.dtype, h), (output, ids, scores)),
    )
    se_kwargs = {'shared_l1_weights': shared_w[0], 'shared_l2_weights': shared_w[1]}
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        y.zero_()
        for dest, inputs in aliases:
            try:
                fp8_fp8_sp_moe(dest, *weights, workspace, routed_inputs=inputs, **se_kwargs)
            except ValueError as exc:
                if 'overlap' not in str(exc):
                    raise
            else:
                raise AssertionError('W8A8 decode accepted overlapping storage')
        if workspace.num_max_tokens_per_rank >= 2:
            adjacent = row(tail + 8, ids.dtype, k)
            fp8_fp8_sp_moe(output, *weights, workspace, routed_inputs=(output, adjacent, scores), **se_kwargs)
        invalid_cases = [
            dict(y=torch._neg_view(y)),
            dict(cumulative_local_expert_recv_stats=torch._neg_view(stats)),
            dict(y=oversized),
            dict(activation_clamp=clamp),
            dict(activation_clamp=1e39),
            dict(fast_math=1),
            dict(activation='relu'),
        ]
        if shared_w[0] is not None:
            invalid_cases.append(dict(shared_l1_weights=shared_w[0], shared_l2_weights=None))
        for kwargs in invalid_cases:
            name = next(iter(kwargs))
            dest = kwargs.pop('y', y)
            call_kw = {**se_kwargs, **kwargs}
            try:
                fp8_fp8_sp_moe(dest, *weights, workspace, **call_kw)
            except (TypeError, ValueError) as exc:
                if 'tensor(' in str(exc):
                    raise AssertionError('W8A8 decode error printed tensor data') from exc
            else:
                raise AssertionError(f'W8A8 decode accepted invalid {name}')


def run_suite(args, *, shared=False):
    import deep_gemm

    group = init_dist()
    rank, ranks = group.rank(), group.size()
    quant = normalize_quantization(args.quantization)
    shared_quant = normalize_quantization(args.shared_quantization or quant) if shared else None
    has_mega_op = (hasattr(deep_gemm, 'fp8_fp8_mega_moe')
                   and hasattr(deep_gemm, 'transform_weights_for_fp8_mega_moe'))
    if args.compare_mega is True and not has_mega_op:
        raise RuntimeError('--compare-mega requested, but deep_gemm.fp8_fp8_mega_moe is unavailable')
    compare_mega = has_mega_op if args.compare_mega is None else args.compare_mega

    hidden, inter, num_experts, topk = MODEL_PRESETS[args.model]
    if args.experts is not None:
        num_experts = args.experts
    geometry = (hidden, inter, num_experts, topk)

    vectors = []
    if args.asymmetric:
        vectors.extend([
            tuple((r + 1) % (args.capacity + 1) for r in range(ranks)),
            (args.capacity,) + (0,) * (ranks - 1),
            (0,) * (ranks - 1) + (args.capacity,),
            (1,) + (min(256, args.capacity),) * (ranks - 1),
            (0,) * ranks,
        ])
    for t in args.tokens:
        vectors.append((t,) * ranks)

    cap = max(args.capacity, max(max(v) for v in vectors))
    x, ids, weights, routed, shared_weights = make_w8a8_workload(
        rank, ranks, cap, geometry, quantization=quant,
        shared=shared, shared_quantization=shared_quant, skew=args.skew)
    if args.mask:
        ids[::2, 0] = -1
        ids[::3, min(1, topk - 1)] = num_experts
        weights[::2, min(2, topk - 1)] = 0.0

    packed_x, packed_sf = quantize_routed_input(x, quant)
    shared_inputs = quantize_shared_input(x, shared_quant) if shared else None

    ws = get_symm_buffer_for_fp8_sp_moe(
        group, num_experts, cap, topk, hidden, inter,
        num_shared_experts=int(shared), quantization=quant,
        shared_quantization=shared_quant)
    sp_routed_w = transform_weights_for_fp8_sp_moe(*routed, quantization=quant)
    sp_shared_w = (transform_weights_for_fp8_sp_moe(*shared_weights, quantization=shared_quant)
                   if shared else (None, None))

    indep_ref = None
    shared_ref = None
    if not compare_mega:
        indep_ref = FP8GroupedReference(*routed[0], *routed[1], rank, ranks,
                                        quantization=quant, fast_math=args.fast_math)
        if shared:
            shared_ref = FP8SharedReference(deep_gemm, *shared_weights, cap, shared_quant)

    mega = mega_w = baseline_se = None
    if compare_mega:
        mega = deep_gemm.get_symm_buffer_for_mega_moe(
            group, num_experts, cap, topk, hidden, inter, mma_type='fp8xfp8', quantization=quant)
        mega_w = deep_gemm.transform_weights_for_fp8_mega_moe(*routed, quantization=quant)
        baseline_se = make_parallel_se(deep_gemm, shared_weights, cap, shared_quant) if shared else None

    ext_x, ext_ids, ext_w = torch.empty_like(x), torch.empty_like(ids), torch.empty_like(weights)
    all_pass = True
    checked_errors = False
    try:
        for case_idx, counts in enumerate(vectors):
            t = counts[rank]
            for prepacked in (False, True) if (case_idx == 0 and min(counts) > 0) else (False,):
                y_sp = torch.empty((t, hidden), dtype=torch.bfloat16, device='cuda')
                y_ref = torch.empty((t, hidden), dtype=torch.bfloat16, device='cuda')
                y_mega_routed = torch.empty_like(y_ref) if (compare_mega and shared) else y_ref
                if prepacked:
                    ws.x[:t].copy_(packed_x[:t])
                    ws.x_sf[:t].copy_(packed_sf[:t])
                    ws.topk_idx[:t].copy_(ids[:t])
                    ws.topk_weights[:t].copy_(weights[:t])
                    routed_args = {}
                else:
                    ext_x[:t].copy_(x[:t])
                    ext_ids[:t].copy_(ids[:t])
                    ext_w[:t].copy_(weights[:t])
                    ws.topk_idx[:t].fill_(-1)
                    ws.topk_weights[:t].zero_()
                    routed_args = {'routed_inputs': (ext_x[:t], ext_ids[:t], ext_w[:t])}
                if shared:
                    ws.shared_x[:t].copy_(shared_inputs[0][:t])
                    ws.shared_x_sf[:t].copy_(shared_inputs[1][:t])

                stats = torch.zeros(num_experts // ranks, dtype=torch.int32, device='cuda')
                if not checked_errors and t > 0:
                    _check_fp8_decode_errors(y_sp, sp_routed_w, ws, stats, sp_shared_w)
                    checked_errors = True
                    stats.zero_()
                    if prepacked:
                        ws.x[:t].copy_(packed_x[:t])
                        ws.x_sf[:t].copy_(packed_sf[:t])
                        ws.topk_idx[:t].copy_(ids[:t])
                        ws.topk_weights[:t].copy_(weights[:t])

                expected_stats = torch.zeros_like(stats)
                bound = max(counts)
                all_ids = [torch.empty((bound, topk), dtype=torch.int64, device='cpu') for _ in range(ranks)]
                local_pad = torch.full((bound, topk), -1, dtype=torch.int64, device='cpu')
                if t > 0:
                    local_pad[:t].copy_(ids[:t].cpu())
                dist.all_gather(all_ids, local_pad, group=group)
                flat = torch.cat(all_ids, dim=0).flatten()
                e_lo, e_hi = rank * (num_experts // ranks), (rank + 1) * (num_experts // ranks)
                valid_local = flat[(flat >= e_lo) & (flat < e_hi)] - e_lo
                if valid_local.numel():
                    expected_stats.copy_(torch.bincount(valid_local, minlength=num_experts // ranks).to(stats.device, torch.int32))

                def sp_step():
                    fp8_fp8_sp_moe(
                        y_sp, *sp_routed_w, ws, stats, activation_clamp=args.clamp,
                        fast_math=args.fast_math,
                        shared_l1_weights=sp_shared_w[0], shared_l2_weights=sp_shared_w[1],
                        **routed_args)

                def run_ref(x_cur, px_cur, psf_cur, ids_cur, w_cur, sh_cur, dest_y, dest_routed):
                    if compare_mega:
                        m_ids = ids_cur.masked_fill((ids_cur < 0) | (ids_cur >= num_experts), -1)

                        def mega_routed():
                            deep_gemm.mega_moe_pre_dispatch(
                                x_cur, m_ids, w_cur, mega.x, mega.x_sf, mega.topk_idx, mega.topk_weights,
                                num_tokens=t, mma_type='fp8xfp8')
                            deep_gemm.fp8_fp8_mega_moe(
                                dest_routed, *mega_w, mega,
                                activation_clamp=args.clamp, fast_math=args.fast_math)

                        step_fn = (baseline_se.bind(mega_routed, dest_routed, sh_cur, args.clamp, out=dest_y)
                                   if shared else mega_routed)
                        _poison(dest_y, dest_routed)
                        step_fn()
                    else:
                        routed_exp = indep_ref(px_cur[:bound], psf_cur[:bound], ids_cur[:bound], w_cur[:bound],
                                               counts, clamp=args.clamp)
                        if shared:
                            se_exp = shared_ref(t, sh_cur, clamp=args.clamp)
                            dest_y.copy_(routed_exp + se_exp)
                        else:
                            dest_y.copy_(routed_exp)

                scratch = _sp_scratch(ws, t, prepacked=prepacked)
                # Eager check
                _poison(y_sp, *scratch)
                stats.zero_()
                sp_step()
                run_ref(x[:t], packed_x, packed_sf, ids[:t] if compare_mega else ids,
                        weights[:t] if compare_mega else weights, shared_inputs, y_ref, y_mega_routed)
                torch.cuda.synchronize()
                dist.barrier(group)

                eager_exact = torch.equal(y_sp.view(torch.int16), y_ref.view(torch.int16))
                eager_max_abs = float((y_sp.float() - y_ref.float()).abs().amax().item()) if t else 0.0
                stats_ok = torch.equal(stats, expected_stats)
                finite_ok = bool(torch.isfinite(y_sp).all() and torch.isfinite(y_ref).all())

                # CUDAGraph capture & replay check
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    sp_step()
                graph_exact = True
                for _ in range(args.replays):
                    _poison(y_sp, *scratch)
                    stats.zero_()
                    graph.replay()
                    torch.cuda.synchronize()
                    graph_exact &= torch.equal(y_sp.view(torch.int16), y_ref.view(torch.int16))
                    graph_exact &= torch.equal(stats, expected_stats)
                dist.barrier(group)

                # Optional A/B alternating graph replay with distinct inputs!
                ab_ok = True
                if args.ab and not prepacked and bound > 0:
                    x_b = x[:bound].flip(0).contiguous()
                    px_b = packed_x[:bound].view(torch.uint8).flip(0).contiguous().view(torch.float8_e4m3fn)
                    psf_b = packed_sf[:bound].flip(0).contiguous()
                    ids_b = ids[:bound].flip(0).contiguous()
                    w_b = weights[:bound].flip(0).contiguous()
                    sh_b = (quantize_shared_input(x_b[:t], shared_quant) if t > 0
                            else (shared_inputs[0][:0], shared_inputs[1][:0])) if shared else None
                    y_ref_b = torch.empty_like(y_ref)
                    y_mega_routed_b = torch.empty_like(y_ref) if (compare_mega and shared) else y_ref_b
                    run_ref(x_b[:t], px_b, psf_b, ids_b[:t] if compare_mega else ids_b,
                            w_b[:t] if compare_mega else w_b, sh_b, y_ref_b, y_mega_routed_b)
                    torch.cuda.synchronize()
                    dist.barrier(group)
                    for step_i in range(4):
                        use_b = step_i % 2 == 1
                        if t > 0:
                            ext_x[:t].copy_(x_b[:t] if use_b else x[:t])
                            ext_ids[:t].copy_(ids_b[:t] if use_b else ids[:t])
                            ext_w[:t].copy_(w_b[:t] if use_b else weights[:t])
                            if shared:
                                ws.shared_x[:t].copy_(sh_b[0] if use_b else shared_inputs[0][:t])
                                ws.shared_x_sf[:t].copy_(sh_b[1] if use_b else shared_inputs[1][:t])
                        _poison(y_sp, *scratch)
                        graph.replay()
                        torch.cuda.synchronize()
                        ref_y = y_ref_b if use_b else y_ref
                        ab_ok &= torch.equal(y_sp.view(torch.int16), ref_y.view(torch.int16))
                    dist.barrier(group)

                passed_local = eager_exact and graph_exact and stats_ok and finite_ok and ab_ok
                check_t = torch.tensor([int(passed_local), int(eager_exact), int(graph_exact), int(stats_ok), int(ab_ok)], dtype=torch.int32)
                dist.all_reduce(check_t, op=dist.ReduceOp.MIN, group=group)
                err_t = torch.tensor([eager_max_abs], dtype=torch.float64)
                dist.all_reduce(err_t, op=dist.ReduceOp.MAX, group=group)
                ok = bool(check_t[0].item())
                all_pass &= ok
                if rank == 0:
                    print(json.dumps({
                        'quant': quant, 'shared_quant': shared_quant, 'E': num_experts,
                        'baseline': 'mega_moe' if compare_mega else 'independent',
                        'tokens': counts, 'prepacked': prepacked,
                        'eager_exact': bool(check_t[1].item()),
                        'graph_exact': bool(check_t[2].item()),
                        'stats_ok': bool(check_t[3].item()),
                        'ab_ok': bool(check_t[4].item()),
                        'max_abs': err_t[0].item(),
                        'passed': ok,
                    }), flush=True)
    finally:
        ws.destroy()
        torch.cuda.synchronize()
        if mega is not None:
            mega.destroy()
        dist.destroy_process_group()

    if not all_pass:
        raise SystemExit(1)


def main(*, shared=False):
    parser = argparse.ArgumentParser(description='Test W8A8 SP-MoE against DeepGEMM W8A8 MegaMoE or independent reference.')
    parser.add_argument('--model', choices=MODEL_PRESETS, default='glm5.3-flash')
    parser.add_argument('--experts', type=int, default=None)
    parser.add_argument('--quantization', choices=('channelwise', 'ptpc', 'blockwise'), default='channelwise')
    parser.add_argument('--shared-quantization', choices=('channelwise', 'ptpc', 'blockwise'), default=None)
    parser.add_argument('--tokens', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument('--capacity', type=int, default=1024)
    parser.add_argument('--clamp', type=parse_clamp, default=10.0)
    parser.add_argument('--no-clamp', dest='clamp', action='store_const', const=None)
    parser.add_argument('--fast-math', dest='fast_math', action='store_true', default=True)
    parser.add_argument('--no-fast-math', dest='fast_math', action='store_false')
    parser.add_argument('--skew', action='store_true')
    parser.add_argument('--mask', action='store_true')
    parser.add_argument('--asymmetric', action='store_true')
    parser.add_argument('--ab', action='store_true')
    parser.add_argument('--replays', type=int, default=3)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--compare-mega', action='store_const', const=True, default=None,
                            help='Compare against DeepGEMM fp8_fp8_mega_moe (default when available).')
    comparison.add_argument('--sp-only', dest='compare_mega', action='store_const', const=False,
                            help='Compare SP MoE against the independent Triton FP8 MMA reference only.')
    args = parser.parse_args()
    run_suite(args, shared=shared)


if __name__ == '__main__':
    main(shared=False)
