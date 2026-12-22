"""Shared benchmark driver for SP MoE decode."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean, median

import torch
import torch.distributed as dist

from tests.common import (
    DEFAULT_TOKENS, MODEL_PRESETS, SerialFP8FP8PTPCSharedExpert,
    init_dist, make_workspace, parse_clamp, quantize_fp8_fp8_ptpc, stage, workload,
)


LOCAL_RANKS = 8


def stage_mega(baseline, packed, scales, ids, weights, scale_view):
    tokens = len(packed)
    baseline.x[:tokens].copy_(packed)
    scale_view(baseline.x_sf, tokens).copy_(scales)
    baseline.topk_idx[:tokens].copy_(ids)
    baseline.topk_weights[:tokens].copy_(weights)
    baseline.topk_idx[tokens:].fill_(-1)
    baseline.topk_weights[tokens:].zero_()


def measure(step, args, group):
    # Materialize lazy JIT modules and buffers before graph capture, even
    # when the caller requests no warmup iterations.
    step()
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier(group)
    graph_events = args.mode == 'graph' and group.size() > LOCAL_RANKS
    event_options = {'enable_timing': True}
    if graph_events:
        event_options['external'] = True
    start, stop = (torch.cuda.Event(**event_options) for _ in range(2))
    graph = None
    if args.mode == 'graph':
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if graph_events:
                # Run a decode before recording the start event to absorb rank launch skew.
                step()
                start.record()
            for _ in range(args.iters):
                step()
            if graph_events:
                stop.record()
        graph.replay()
        torch.cuda.synchronize()
    samples = []
    for _ in range(args.repeats):
        dist.barrier(group)
        if not graph_events:
            start.record()
        if graph is None:
            for _ in range(args.iters):
                step()
        else:
            graph.replay()
        if graph_events:
            torch.cuda.synchronize()
        else:
            stop.record()
            stop.synchronize()
        samples.append(1000 * start.elapsed_time(stop) / args.iters)
    slowest = torch.tensor(samples, dtype=torch.float64, device='cpu')
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX, group=group)
    return {'median_us': median(slowest.tolist()), 'samples_us': slowest.tolist()}


def run(args, group, *, cases, scale_view, quantization, shared_fp8_fp8_ptpc):
    rank, ranks = group.rank(), group.size()
    capacity = max(args.tokens)
    geometry = MODEL_PRESETS[args.model]
    hidden, intermediate, experts, topk = geometry
    decode_routed, transform = cases.decode, cases.transform
    x, ids, route_weights, routed, shared_fp8_fp8_ptpc_weights = workload(
        rank, ranks, capacity, geometry, shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc, skew=args.skew)
    if not args.include_pre_dispatch:
        packed, scales = cases.quantize(x)
    shared_inputs = quantize_fp8_fp8_ptpc(x) if shared_fp8_fp8_ptpc else None
    output = torch.empty_like(x)
    candidate = baseline = baseline_shared = None
    baseline_name = 'mega_moe_ptpc' if shared_fp8_fp8_ptpc else 'mega_moe'
    try:
        if args.arm != 'baseline':
            candidate = make_workspace(group, capacity, geometry, cases=cases,
                                       shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)
            packed_routed_weights = transform(*routed)
            shared_w1, shared_w2 = (transform(*shared_fp8_fp8_ptpc_weights)
                                    if shared_fp8_fp8_ptpc else (None, None))
            if not args.include_pre_dispatch:
                stage(candidate, packed, scales, ids, route_weights, shared_inputs)
            elif shared_inputs is not None:
                candidate.shared_x.copy_(shared_inputs[0])
                candidate.shared_x_sf.copy_(shared_inputs[1])
        if args.arm != 'sp':
            import deep_gemm

            baseline = deep_gemm.get_symm_buffer_for_mega_moe(group, experts, capacity, topk, hidden, intermediate,
                                                             **cases.MEGA_OPTIONS)
            baseline_decode = cases.mega_decode(deep_gemm)
            baseline_weights = cases.mega_transform(deep_gemm)(*routed)
            if shared_fp8_fp8_ptpc:
                baseline_shared = SerialFP8FP8PTPCSharedExpert(deep_gemm, *shared_fp8_fp8_ptpc_weights, capacity)

        rows = []
        for t in args.tokens:
            y, hidden_states, route_ids, weights = output[:t], x[:t], ids[:t], route_weights[:t]
            shared_step = baseline_shared.bind(t, shared_inputs, args.clamp) if baseline_shared is not None else None

            def sp_step():
                if args.include_pre_dispatch:
                    values, sf = cases.quantize(hidden_states)
                    candidate.x[:t].copy_(values)
                    candidate.x_sf[:t].copy_(sf)
                    candidate.topk_idx[:t].copy_(route_ids)
                    candidate.topk_weights[:t].copy_(weights)
                decode_routed(y, *packed_routed_weights, candidate, activation_clamp=args.clamp,
                              shared_l1_weights=shared_w1, shared_l2_weights=shared_w2)

            def prepare_mega():
                deep_gemm.mega_moe_pre_dispatch(
                    hidden_states, route_ids, weights, baseline.x, baseline.x_sf,
                    baseline.topk_idx, baseline.topk_weights, num_tokens=t, **cases.MEGA_OPTIONS)

            def baseline_step():
                if args.include_pre_dispatch:
                    prepare_mega()
                baseline_decode(y, *baseline_weights, baseline, activation_clamp=args.clamp)
                if shared_step is not None:
                    y.add_(shared_step())

            row = {'tokens_per_rank': t}
            if baseline is not None:
                if not args.include_pre_dispatch:
                    stage_mega(baseline, packed[:t], scales[:t], route_ids, weights, scale_view)
                row[baseline_name] = measure(baseline_step, args, group)
            if candidate is not None:
                row['sp_moe'] = measure(sp_step, args, group)
            if baseline is not None and candidate is not None:
                row['speedup'] = row[baseline_name]['median_us'] / row['sp_moe']['median_us']
            rows.append(row)
            if rank == 0:
                print(json.dumps(row, allow_nan=False), flush=True)
        report = {
            'torch': str(torch.__version__),
            'deep_gemm': version('deep-gemm') if baseline is not None else None,
            'model': args.model, 'shared_expert': shared_fp8_fp8_ptpc,
            'routed_precision': cases.PRECISION,
            'hidden': hidden, 'intermediate': intermediate, 'experts': experts, 'topk': topk,
            'ranks': ranks, 'mode': args.mode,
            'setup_iterations': 1, 'graph_prime_replays': int(args.mode == 'graph'),
            'warmup': args.warmup, 'iterations': args.iters, 'repeats': args.repeats,
            'timing_scope': 'routed_input_and_decode' if args.include_pre_dispatch else 'decode',
            'activation_clamp': args.clamp, 'skew': args.skew, 'results': rows,
        }
        report['input_quantization'] = quantization
        if candidate is not None:
            report['sp_moe_dispatch_ces'] = candidate.dispatch_ces
        if baseline is not None:
            report['mega_moe_pre_dispatch_timed'] = args.include_pre_dispatch
        if baseline_shared is not None:
            report['baseline_shared_swiglu'] = 'triton_silu_and_mul_post_per_token_quant_fp8'
        if args.mode == 'graph' and ranks > LOCAL_RANKS:
            report['timing'] = 'graph_events_after_decode_rendezvous'
        if baseline is not None and candidate is not None:
            base_mean = mean(row[baseline_name]['median_us'] for row in rows)
            sp_mean = mean(row['sp_moe']['median_us'] for row in rows)
            report['comparison'] = {
                f'{baseline_name}_mean_us': base_mean,
                'sp_moe_mean_us': sp_mean,
                'speedup_from_mean_latency': base_mean / sp_mean,
                'mean_of_pointwise_speedups': mean(row['speedup'] for row in rows),
                'mean_latency_reduction_pct': 100 * (1 - sp_mean / base_mean),
            }
            if rank == 0:
                print(json.dumps({'comparison': report['comparison']}, allow_nan=False), flush=True)
        return report
    finally:
        if candidate is not None:
            candidate.destroy()
        if baseline is not None:
            torch.cuda.synchronize()
            baseline.destroy()


def main(*, cases, scale_view, quantization, shared_fp8_fp8_ptpc, supports_pre_dispatch=False):
    precision = cases.PRECISION.upper()
    variant = 'fused SE' if shared_fp8_fp8_ptpc else 'routed decode'
    baseline = 'MegaMoE plus serial PTPC SE' if shared_fp8_fp8_ptpc else 'MegaMoE'
    description = f'Time {precision} {variant} against {baseline}.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--model', choices=MODEL_PRESETS, default='dsv4.1-flash')
    parser.add_argument('--tokens', type=int, nargs='+', default=DEFAULT_TOKENS)
    parser.set_defaults(include_pre_dispatch=False)
    if supports_pre_dispatch:
        parser.add_argument('--include-pre-dispatch', action='store_true',
                            help='Time routed BF16 input quantization and staging on both arms. SE inputs stay staged.')
    parser.add_argument('--mode', choices=('graph', 'eager'), default='graph')
    parser.add_argument('--arm', choices=('both', 'sp', 'baseline'), default='both')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iters', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--clamp', type=parse_clamp, default=10.0)
    parser.add_argument('--skew', action='store_true')
    parser.add_argument('--output-json', type=Path)
    args = parser.parse_args()
    cases.validate_world(parser, int(os.environ.get('WORLD_SIZE', 0)))
    if min(args.tokens) < 1 or args.warmup < 0 or min(args.iters, args.repeats) < 1:
        parser.error('expected positive token counts, a nonnegative warmup and positive iterations and repeats')
    group = init_dist()
    try:
        report = run(args, group, cases=cases, scale_view=scale_view, quantization=quantization,
                     shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)
        if args.output_json and group.rank() == 0:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    finally:
        dist.destroy_process_group()
