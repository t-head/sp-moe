"""Benchmark W8A8 SP-MoE (PTPC & Blockwise, RO & fused SE) against DeepGEMM W8A8 MegaMoE."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist

from benchmarks.common import measure
from sp_moe import (
    fp8_fp8_sp_moe,
    get_symm_buffer_for_fp8_sp_moe,
    transform_weights_for_fp8_sp_moe,
)
from sp_moe.layout.fp8_sp_moe import normalize_quantization
from tests.common import MODEL_PRESETS, init_dist, parse_clamp
from tests.fp8_sp_moe_cases import (
    make_parallel_se,
    make_w8a8_workload,
    quantize_routed_input,
    quantize_shared_input,
)


@torch.inference_mode()
def run(args, group, *, shared=False):
    rank, ranks = group.rank(), group.size()
    graph_lead_in = args.mode == 'graph' and ranks > int(os.environ['LOCAL_WORLD_SIZE'])
    quant = normalize_quantization(args.quantization)
    shared_quant = normalize_quantization(args.shared_quantization or quant) if shared else None
    hidden, intermediate, experts, topk = MODEL_PRESETS[args.model]
    if args.experts is not None:
        experts = args.experts
    geometry = (hidden, intermediate, experts, topk)
    capacity = args.capacity

    x, ids, route_weights, routed, shared_weights = make_w8a8_workload(
        rank, ranks, capacity, geometry, quantization=quant,
        shared=shared, shared_quantization=shared_quant, skew=args.skew)
    if not args.include_pre_dispatch and args.arm != 'baseline':
        packed, scales = quantize_routed_input(x, quant)
    shared_inputs = quantize_shared_input(x, shared_quant) if shared else None
    output = torch.empty_like(x)
    candidate = baseline = baseline_shared = None
    baseline_name = f'mega_moe_{shared_quant}_se' if shared else 'mega_moe'
    try:
        if args.arm != 'baseline':
            candidate = get_symm_buffer_for_fp8_sp_moe(
                group, experts, capacity, topk, hidden, intermediate,
                num_shared_experts=int(shared), quantization=quant,
                shared_quantization=shared_quant)
            packed_routed_w = transform_weights_for_fp8_sp_moe(*routed, quantization=quant)
            shared_w1, shared_w2 = (
                transform_weights_for_fp8_sp_moe(*shared_weights, quantization=shared_quant)
                if shared else (None, None))
            if not args.include_pre_dispatch:
                candidate.x[:capacity].copy_(packed)
                candidate.x_sf[:capacity].copy_(scales)
                candidate.topk_idx[:capacity].copy_(ids)
                candidate.topk_weights[:capacity].copy_(route_weights)
            if shared_inputs is not None:
                candidate.shared_x.copy_(shared_inputs[0])
                candidate.shared_x_sf.copy_(shared_inputs[1])
        if args.arm != 'sp':
            import deep_gemm

            baseline = deep_gemm.get_symm_buffer_for_mega_moe(
                group, experts, capacity, topk, hidden, intermediate,
                mma_type='fp8xfp8', quantization=quant)
            baseline_w = deep_gemm.transform_weights_for_fp8_mega_moe(*routed, quantization=quant)
            if shared:
                baseline_shared = make_parallel_se(deep_gemm, shared_weights, capacity, shared_quant)

        rows = [{'tokens_per_rank': t} for t in args.tokens]
        references = []
        if baseline is not None:
            for row in rows:
                t = row['tokens_per_rank']
                y, hidden_states, route_ids, weights = output[:t], x[:t], ids[:t], route_weights[:t]

                def prepare_mega():
                    deep_gemm.mega_moe_pre_dispatch(
                        hidden_states, route_ids, weights, baseline.x, baseline.x_sf,
                        baseline.topk_idx, baseline.topk_weights, num_tokens=t, mma_type='fp8xfp8')

                def baseline_step():
                    if args.include_pre_dispatch:
                        prepare_mega()
                    deep_gemm.fp8_fp8_mega_moe(y, *baseline_w, baseline, activation_clamp=args.clamp)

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
                    fp8_fp8_sp_moe(
                        y, *packed_routed_w, candidate, activation_clamp=args.clamp,
                        shared_l1_weights=shared_w1, shared_l2_weights=shared_w2, **routed_args)

                row['sp_moe'] = measure(sp_step, y, args, group, graph_lead_in)
            if references:
                exact = torch.equal(y.view(torch.int16), references[index].view(torch.int16))
                valid = torch.tensor(int(exact), dtype=torch.int32, device='cpu')
                dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
                if not valid.item():
                    max_err = float((y.float() - references[index].float()).abs().amax().item())
                    raise AssertionError(f'W8A8 SP MoE and MegaMoE outputs differ at T={t} (max_abs={max_err})')
                row['speedup'] = row[baseline_name]['median_us'] / row['sp_moe']['median_us']
            if rank == 0:
                print(json.dumps(row, allow_nan=False), flush=True)

        report = {
            'torch': str(torch.__version__),
            'deep_gemm': version('deep-gemm') if baseline is not None else None,
            'model': args.model, 'shared_expert': shared,
            'routed_precision': 'w8a8',
            'quantization': quant, 'shared_quantization': shared_quant,
            'hidden': hidden, 'intermediate': intermediate, 'experts': experts, 'topk': topk,
            'ranks': ranks, 'mode': args.mode, 'backend': dist.get_backend(group),
            'setup_iterations': 1, 'graph_prime_replays': int(args.mode == 'graph'),
            'untimed_forwards_per_batch': int(graph_lead_in),
            'warmup': args.warmup, 'iterations': args.iters, 'repeats': args.repeats,
            'timing_scope': 'bf16_input_to_bf16_output' if args.include_pre_dispatch else 'decode',
            'timing': 'batch_graph_replay' if args.mode == 'graph' else 'batch_eager',
            'rank_reduction': 'max_per_batch',
            'capacity': capacity, 'activation_clamp': args.clamp, 'skew': args.skew,
            'results': rows,
        }
        if candidate is not None:
            report['sp_moe_dispatch_ces'] = candidate.dispatch_ces
        if baseline is not None:
            report['mega_moe_pre_dispatch_timed'] = args.include_pre_dispatch
        if baseline_shared is not None:
            report['baseline_shared_execution'] = 'parallel_streams'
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


def main(*, shared=False):
    parser = argparse.ArgumentParser(description='Benchmark W8A8 SP MoE vs DeepGEMM W8A8 MegaMoE.')
    parser.add_argument('--model', choices=MODEL_PRESETS, default='glm5.3-flash')
    parser.add_argument('--experts', type=int, default=None)
    parser.add_argument('--quantization', choices=('channelwise', 'ptpc', 'blockwise'), default='channelwise')
    parser.add_argument('--shared-quantization', choices=('channelwise', 'ptpc', 'blockwise'), default=None)
    parser.add_argument('--num-tokens', '--tokens', dest='tokens', type=int, nargs='+',
                        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument('--num-max-tokens-per-rank', '--capacity', dest='capacity', type=int, default=None)
    parser.add_argument('--skew', action='store_true')
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument('--include-pre-dispatch', action='store_true')
    timing.add_argument('--decode-only', dest='include_pre_dispatch', action='store_false')
    parser.set_defaults(include_pre_dispatch=True)
    parser.add_argument('--mode', choices=('graph', 'eager'), default='graph')
    parser.add_argument('--arm', choices=('both', 'sp', 'baseline'), default='both')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iterations', '--iters', dest='iters', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--clamp', type=parse_clamp, default=10.0)
    parser.add_argument('--output-json', type=Path)
    args = parser.parse_args()
    if args.capacity is None:
        args.capacity = max(args.tokens)
    if args.capacity < max(args.tokens):
        parser.error('every token count must fit the workspace capacity')
    if min(args.tokens) < 1 or args.warmup < 0 or min(args.iters, args.repeats) < 1:
        parser.error('expected positive token counts, a nonnegative warmup and positive iterations and repeats')
    group = init_dist()
    try:
        report = run(args, group, shared=shared)
        if args.output_json and group.rank() == 0:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    finally:
        dist.destroy_process_group()
