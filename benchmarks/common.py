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
    DEFAULT_TOKENS, MODEL_PRESETS, ParallelPTPCSharedExpert,
    init_dist, make_workspace, parse_clamp, quantize_fp8_fp8_ptpc, stage, workload,
)


def measure(step, output, args, group, graph_lead_in):
    """Time exactly args.iters complete forwards per event pair."""
    output.fill_(float('nan'))
    torch.cuda.synchronize()
    dist.barrier(group)
    step()
    expected = output.clone()
    torch.cuda.synchronize()
    dist.barrier(group)
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier(group)

    def batch():
        for _ in range(args.iters):
            step()

    start = torch.cuda.Event(enable_timing=True, external=graph_lead_in)
    end = torch.cuda.Event(enable_timing=True, external=graph_lead_in)

    def record(forward_batch):
        start.record()
        forward_batch()
        end.record()

    if args.mode == 'graph':
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if graph_lead_in:
                # Absorb cross-rank launch skew before the first timed forward on every replay.
                step()
                record(batch)
            else:
                batch()
        dist.barrier(group)
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group)
        batch = graph.replay

    samples = []
    valid = bool(torch.isfinite(expected).all())
    for _ in range(args.repeats):
        # A replay that misses a write must not inherit the previous batch's result.
        output.fill_(float('nan'))
        torch.cuda.synchronize()
        dist.barrier(group)
        if graph_lead_in:
            batch()
        else:
            record(batch)
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / args.iters)
        valid &= torch.equal(output.view(torch.int16), expected.view(torch.int16))

    # A rank-local exception during the replay loop can strand the other ranks.
    check = torch.tensor(int(valid), dtype=torch.int32, device='cpu')
    dist.all_reduce(check, op=dist.ReduceOp.MIN, group=group)
    if not check.item():
        raise AssertionError(f'{step.__name__} returned nonfinite or inconsistent output at {len(output)} tokens')
    slowest = torch.tensor(samples, dtype=torch.float64, device='cpu')
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX, group=group)
    samples = slowest.tolist()
    latency = median(samples)
    return {'median_us': latency, 'min_us': min(samples), 'max_us': max(samples), 'samples_us': samples,
            'tokens_per_second': len(output) * group.size() * 1e6 / latency}


@torch.inference_mode()
def run(args, group, *, cases, quantization, shared_fp8_fp8_ptpc):
    rank, ranks = group.rank(), group.size()
    graph_lead_in = args.mode == 'graph' and ranks > int(os.environ['LOCAL_WORLD_SIZE'])
    capacity = args.capacity
    geometry = MODEL_PRESETS[args.model]
    hidden, intermediate, experts, topk = geometry
    decode_routed, transform = cases.decode, cases.transform
    x, ids, route_weights, routed, shared_fp8_fp8_ptpc_weights = workload(
        rank, ranks, capacity, geometry, shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc, skew=args.skew)
    if not args.include_pre_dispatch and args.arm != 'baseline':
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
                baseline_shared = ParallelPTPCSharedExpert(deep_gemm, *shared_fp8_fp8_ptpc_weights, capacity)

        # Complete one sweep per arm. Interleaving captures can affect
        # subsequent replay times. Keep only the BF16 outputs for the cross-arm check.
        rows = [{'tokens_per_rank': t} for t in args.tokens]
        references = []
        if baseline is not None:
            for row in rows:
                t = row['tokens_per_rank']
                y, hidden_states, route_ids, weights = output[:t], x[:t], ids[:t], route_weights[:t]

                def prepare_mega():
                    deep_gemm.mega_moe_pre_dispatch(
                        hidden_states, route_ids, weights, baseline.x, baseline.x_sf,
                        baseline.topk_idx, baseline.topk_weights, num_tokens=t, **cases.MEGA_OPTIONS)

                def baseline_step():
                    if args.include_pre_dispatch:
                        prepare_mega()
                    baseline_decode(y, *baseline_weights, baseline, activation_clamp=args.clamp)

                if not args.include_pre_dispatch:
                    prepare_mega()
                if baseline_shared is not None:
                    baseline_step = baseline_shared.bind(baseline_step, y, shared_inputs, args.clamp, out=y)
                row[baseline_name] = measure(baseline_step, y, args, group, graph_lead_in)
                if candidate is not None:
                    references.append(y.clone())

        for index, row in enumerate(rows):
            if candidate is not None:
                t = row['tokens_per_rank']
                y, hidden_states, route_ids, weights = output[:t], x[:t], ids[:t], route_weights[:t]
                routed_args = {'routed_inputs': (hidden_states, route_ids, weights)} if args.include_pre_dispatch else {}

                def sp_step():
                    decode_routed(y, *packed_routed_weights, candidate, activation_clamp=args.clamp,
                                  shared_l1_weights=shared_w1, shared_l2_weights=shared_w2, **routed_args)

                row['sp_moe'] = measure(sp_step, y, args, group, graph_lead_in)
            if references:
                exact = torch.equal(y.view(torch.int16), references[index].view(torch.int16))
                valid = torch.tensor(int(exact), dtype=torch.int32, device='cpu')
                dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
                if not valid.item():
                    raise AssertionError(f'SP MoE and MegaMoE outputs differ at {t} tokens per rank')
                row['speedup'] = row[baseline_name]['median_us'] / row['sp_moe']['median_us']
            if rank == 0:
                print(json.dumps(row, allow_nan=False), flush=True)
        report = {
            'torch': str(torch.__version__),
            'deep_gemm': version('deep-gemm') if baseline is not None else None,
            'model': args.model, 'shared_expert': shared_fp8_fp8_ptpc,
            'routed_precision': cases.PRECISION,
            'hidden': hidden, 'intermediate': intermediate, 'experts': experts, 'topk': topk,
            'ranks': ranks, 'mode': args.mode, 'backend': dist.get_backend(group),
            'setup_iterations': 1, 'graph_prime_replays': int(args.mode == 'graph'),
            'untimed_forwards_per_batch': int(graph_lead_in),
            'warmup': args.warmup, 'iterations': args.iters, 'repeats': args.repeats,
            'timing_scope': 'bf16_input_to_bf16_output' if args.include_pre_dispatch else 'decode',
            'timing': 'batch_graph_replay' if args.mode == 'graph' else 'batch_eager',
            'rank_reduction': 'max_per_batch',
            'activation_clamp': args.clamp, 'skew': args.skew,
            'capacity': capacity, 'results': rows,
        }
        report['input_quantization'] = quantization
        if candidate is not None:
            report['sp_moe_dispatch_ces'] = candidate.dispatch_ces
        if baseline is not None:
            report['mega_moe_pre_dispatch_timed'] = args.include_pre_dispatch
        if baseline_shared is not None:
            report['baseline_shared_execution'] = 'parallel_streams'
            report['baseline_shared_swiglu'] = 'triton_silu_and_mul_post_per_token_quant_fp8'
        if baseline is not None and candidate is not None:
            base_mean = mean(row[baseline_name]['median_us'] for row in rows)
            sp_mean = mean(row['sp_moe']['median_us'] for row in rows)
            report['measurement_order'] = [baseline_name, 'sp_moe']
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


def main(*, cases, quantization, shared_fp8_fp8_ptpc):
    precision = cases.PRECISION.upper()
    variant = 'fused SE' if shared_fp8_fp8_ptpc else 'routed decode'
    baseline = 'MegaMoE and PTPC SE on parallel streams' if shared_fp8_fp8_ptpc else 'MegaMoE'
    description = f'Time {precision} {variant} against {baseline}.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--model', choices=MODEL_PRESETS, default='dsv4.1-flash')
    parser.add_argument('--num-tokens', '--tokens', dest='tokens', type=int, nargs='+', default=DEFAULT_TOKENS)
    parser.add_argument('--num-max-tokens-per-rank', '--capacity', dest='capacity', type=int)
    parser.add_argument('--skew', action='store_true', help='Route every token to the first top-k experts.')
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument('--include-pre-dispatch', action='store_true',
                        help='Time both arms from routed BF16 input (default). SE inputs stay staged.')
    timing.add_argument('--decode-only', dest='include_pre_dispatch', action='store_false',
                        help='Time only decode with reusable, locally prepared routed inputs.')
    parser.set_defaults(include_pre_dispatch=True)
    parser.add_argument('--mode', choices=('graph', 'eager'), default='graph')
    parser.add_argument('--arm', choices=('both', 'sp', 'baseline'), default='both')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iterations', '--iters', dest='iters', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--clamp', type=parse_clamp, default=10.0)
    parser.add_argument('--output-json', type=Path)
    args = parser.parse_args()
    cases.validate_world(parser, int(os.environ.get('WORLD_SIZE', 0)))
    if args.capacity is None:
        args.capacity = max(args.tokens)
    if args.capacity < max(args.tokens):
        parser.error('every token count must fit the workspace capacity')
    if min(args.tokens) < 1 or args.warmup < 0 or min(args.iters, args.repeats) < 1:
        parser.error('expected positive token counts, a nonnegative warmup and positive iterations and repeats')
    if cases.PRECISION == 'w4a4' and not args.include_pre_dispatch and args.arm != 'sp':
        import deep_gemm

        # Before Stage 1 dispatch, pre_dispatch published remote scales every
        # forward. Reusing them can stall peers. Both layouts expose 4-D x_sf.
        dispatch = Path(deep_gemm.__file__).parent / 'include/deep_gemm/impls/mega_moe_dispatch.cuh'
        if not dispatch.is_file():
            parser.error('W4A4 --decode-only needs MegaMoE with Stage 1 dispatch. '
                         'Use --include-pre-dispatch to compare both or --arm sp for SP alone.')
    group = init_dist()
    try:
        report = run(args, group, cases=cases, quantization=quantization,
                     shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)
        if args.output_json and group.rank() == 0:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    finally:
        dist.destroy_process_group()
