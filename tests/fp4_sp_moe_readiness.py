"""Fixed-address A/B readiness for the W4A4 routed and fused SE paths."""

import torch
import torch.distributed as dist

from . import fp4_sp_moe_cases as cases
from .common import (
    EAGER_REPEATS_PER_VARIANT, FP8FP8PTPCSharedExpert, MODEL_PRESETS, make_workspace,
    _ab_input, _ab_matches, _ab_reference, _addresses, _check_ab_references,
    _max_abs_error, _poison_outputs, _sp_scratch, stage, workload,
)


def _routing_cases(variants, rank, ranks, geometry, tokens, shared):
    yield 'rank_zero', variants, None
    experts, topk = geometry[2:]
    local = experts // ranks
    routes = tokens * topk
    if (ranks, tokens, experts, topk) == (32, 128, 384, 6):
        # Each of the 12 experts fits one M96 tile.
        height = 96
        even = [64] * local
        edges_a = [1, 16, 17, 32, 33, 96, 96, 96, 96, 96, 96, 93]
        edges_b = [47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 1]
        cases = [('m96_even', (even, even)), ('m96_edges', (edges_a, edges_b))]
    elif shared and ranks in (8, 16, 32) and (experts, topk) == (384, 6) and routes in (24 * local, 32 * local):
        # Stay within the ring. Alternate full 16-row stripes with partial
        # and empty ones, including an expert spilling into a second M48 tile.
        height = 48
        edges = [15, 16, 17, 31, 32, 33, 47, 48, 49]
        rest = local - len(edges)
        rows, extra = divmod(routes - sum(edges), rest)
        edges.extend(rows + (e < extra) for e in range(rest))
        cases = [('m48_even_edges', ([routes // local] * local, edges))]
    else:
        return

    j = torch.arange(routes, device='cuda').view(tokens, topk) + rank * routes
    for name, counts in cases:
        inputs, expected = [], []
        for v, (packed, scales, _, weights, dense) in enumerate(variants):
            # Each block of EP consecutive slots visits every owner once.
            # The six slots of a token are distinct. Rotate owners in B.
            expert = torch.tensor([e for e, n in enumerate(counts[v]) for _ in range(n)], device='cuda')
            ids = ((j + 7 * v) % ranks) * local + expert[j // ranks]
            inputs.append((packed, scales, ids, weights, dense))
            tiles = sum((n + height - 1) // height for n in counts[v])
            expected.append((tiles, routes, height))
        yield name, inputs, expected


def _stripes_ready(workspace, tiles, routes, height):
    # Every CTA that claims stripes also claims exactly one exit ticket.
    q = workspace._role_meta[:15].cpu().tolist()
    blocks = workspace._placement[21].item()
    tickets = tiles * (height // 16)
    return (q[2] == tiles and q[7] == routes and blocks > 0 and q[14] == tickets + blocks
            and workspace._tile_ready[:tiles].tolist() == [height] * tiles)


def check_alternating(args, group, shared):
    import deep_gemm

    rank, ranks, tokens = group.rank(), group.size(), args.num_tokens
    geometry = MODEL_PRESETS[args.model]
    _, _, _, routed, dense = workload(rank, ranks, args.capacity, geometry,
                                       shared_fp8_fp8_ptpc=shared, weight_seed=args.seed + rank * 104729)
    ref = cases.ReferenceMoE(deep_gemm, *routed[0], *routed[1], rank, ranks)
    dense_ref = FP8FP8PTPCSharedExpert(deep_gemm, *dense, args.capacity) if shared else None
    w1, w2 = cases.transform(*routed)
    s1, s2 = cases.transform(*dense) if shared else (None, None)
    inputs = [_ab_input(tokens, rank, ranks, geometry, args.seed, v, shared, cases.quantize) for v in range(2)]
    output = torch.empty((tokens, geometry[0]), dtype=torch.bfloat16, device='cuda')
    workspace = make_workspace(group, args.capacity, geometry, cases=cases,
                               shared_fp8_fp8_ptpc=shared)
    weights = (w1, w2, s1, s2)
    addresses = _addresses(workspace, output, weights)
    scratch = _sp_scratch(workspace, tokens)
    graph = None

    def launch():
        cases.decode(output, w1, w2, workspace,
                     activation_clamp=args.clamp, shared_l1_weights=s1, shared_l2_weights=s2)

    results = []
    separations = []
    try:
        for name, variants, credits in _routing_cases(inputs, rank, ranks, geometry, tokens, shared):
            references = [_ab_reference(ref, dense_ref, data, ranks, args.clamp) for data in variants]
            separations.append(_check_ab_references(
                group, name, variants, references, workspace, launch, output, scratch))

            stage(workspace, *variants[0])
            torch.cuda.synchronize()
            dist.barrier(group)
            if args.mode == 'graph' and graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    launch()
            for replay in range(args.replays + 1):
                v = replay % 2
                stage(workspace, *variants[v])
                _poison_outputs(output, *scratch)
                if graph is None:
                    launch()
                else:
                    graph.replay()
                current = _max_abs_error(output, references[v].output)
                previous = _max_abs_error(output, references[1 - v].output)
                fixed = _addresses(workspace, output, weights) == addresses
                finite = bool(torch.isfinite(output).all())
                # Reduce worst-case evidence. A stale result on any rank fails the entire replay.
                exact, routed_ok, shared_ok = _ab_matches(workspace, output, *references[v])
                credits_ok = credits is None or _stripes_ready(workspace, *credits[v])
                ok = finite and fixed and exact and routed_ok and shared_ok and credits_ok
                info = torch.tensor([ok, fixed, finite, -current, previous, routed_ok, shared_ok, credits_ok],
                                    dtype=torch.float64, device='cpu')
                dist.all_reduce(info, op=dist.ReduceOp.MIN, group=group)
                results.append(dict(routing=name, step=replay - 1, variant='AB'[v], passed=bool(info[0]),
                                    addresses_unchanged=bool(info[1]), finite=bool(info[2]),
                                    routed_exact=bool(info[5]), shared_exact=bool(info[6]), credits_ok=bool(info[7]),
                                    current_max_abs=abs(float(info[3])), min_previous_max_abs=float(info[4])))
                if not info[0]:
                    raise AssertionError(f'Readiness replay {replay} failed: {results[-1]}')
        return dict(model=args.model, ranks=ranks, shared_expert=shared, routed_precision=cases.PRECISION,
                    tokens_per_rank=tokens, readiness_mode=args.mode, readiness_steps=args.replays,
                    eager_repeats_per_variant=EAGER_REPEATS_PER_VARIANT,
                    min_reference_separation=min(separations), seed=args.seed,
                    checked_cases_per_rank=len(results), all_pass=True, results=results)
    finally:
        graph = None
        workspace.destroy()
