"""Fixed-address A/B readiness for the W4A4 routed and fused SE paths."""

import torch
import torch.distributed as dist

from sp_moe.jit_kernels.heuristics.fp4_sp_moe import _compact, use_deep_pipeline
from . import fp4_sp_moe_cases as cases
from .common import (
    EAGER_REPEATS_PER_VARIANT, FP8FP8PTPCSharedExpert, MODEL_PRESETS, make_workspace,
    _ab_input, _ab_matches, _ab_reference, _addresses, _check_ab_references,
    _max_abs_error, _poison_outputs, _sp_scratch, stage, workload,
)


def _routing_cases(variants, rank, ranks, geometry, tokens, workspace):
    experts, topk = geometry[2:]
    local = experts // ranks
    routes = tokens * topk
    # Expected slot heights for the fixed-address DSV4.1-Flash cases.
    # Rank zero receives every route and can wrap the ring several times.
    height = None
    if (experts, topk) == (384, 6):
        height = {
            (8, 128): 48 if workspace.num_shared_experts else 32, (8, 256): 48, (16, 128): 48, (16, 256): 96,
            (32, 128): 96, (32, 256): 160, (64, 64): 96,
            (64, 256): 160 if workspace.dispatch_ces == 1 else 96,
        }.get((ranks, tokens))
        # EP32 keeps the M96 routed pitch when SE switches to a larger tile.
        if ranks == 32 and 128 < tokens <= 160:
            height = 96
    if ranks in (8, 64) and local == topk == 6 and tokens >= 120 and workspace.dispatch_ces == 1:
        height = 160
    if experts == 384:
        yield 'rank_zero', variants, height
    if local == topk == 6 and height == 160 and tokens == 128:
        # Every token visits all six experts on its destination rank. Send
        # the surplus to rank one to put a chosen tail in a reused slot.
        full = (tokens * ranks - 144) // height
        if (full + 1) * local <= workspace._ring_rows // height:
            raise AssertionError('Tall-slot readiness requires a reused slot')
        # The regular EP64 rank_zero case already ends with 128 live rows.
        tails = [('m144_wrap', (129, 144))]
        if ranks == 8:
            tails.insert(0, ('m128_wrap', (128, 129)))
        for name, sizes in tails:
            inputs = []
            for (x, sf, ids, weights, dense), tail in zip(variants, sizes, strict=True):
                keep, extra = divmod(full * height + tail, ranks)
                target = ids.clone()
                target[keep + (rank < extra):] += local
                inputs.append((x, sf, target, weights, dense))
            yield name, inputs, height
    if ranks == 64 and routes <= 16:
        # Exercise both publisher warps, including a spill for each destination.
        across = [(x, sf, ids + ((rank + 32) % ranks) * local, weights, dense)
                  for x, sf, ids, weights, dense in variants]
        yield 'across_halves', across, None
    if (ranks, tokens, experts, topk) == (32, 256, 384, 6):
        # M192 switches gate pairing at 64 and enables a second W2 range
        # above 128. Even owners get exact peaks, odd owners take the
        # remaining routes so every output slot has a producer.
        peer = (rank + ranks // 2) % ranks
        row = torch.arange(tokens, device='cuda')[:, None]
        slot = torch.arange(topk, device='cuda')
        for peak in (64, 128):
            inputs = []
            for v, (x, _, _, weights, dense) in enumerate(variants):
                if peer % 2:
                    ids = (peer * local + topk + slot).expand(tokens, -1)
                else:
                    counts = slot.new_tensor([1, 15, 31, 32, 33, peak + v])
                    ids = (peer + (row >= counts)) * local + slot
                inputs.append((x, None, ids.contiguous(), weights, dense))
            yield f'm192_peak_{peak}', inputs, 160
    if (ranks, tokens) in ((32, 128), (64, 64)) and (experts, topk) == (384, 6):
        # Each expert fits one M96 tile.
        height = 96
        even = [64] * local
        if local == 6:
            edges_a = [1, 31, 64, 96, 96, 96]
            edges_b = [47, 48, 49, 65, 79, 96]
        else:
            edges_a = [1, 16, 17, 32, 33, 96, 96, 96, 96, 96, 96, 93]
            edges_b = [47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 1]
        cases = [('m96_even', (even, even)), ('m96_edges', (edges_a, edges_b))]
    elif ranks == 64 and height == 160 and tokens in (123, 124, 127, 128, 129):
        # Alternate six single-slot experts with a spill across the M160 boundary.
        # Keep the 193-row spill and adjust one expert per input so that
        # both distributions have exactly tokens * topk routes.
        trim = (128 - tokens) * topk
        cases = [('m192_split_spill', ([65, 127, 128, 129, 159, 160 - trim], [63 - trim, 64, 96, 161, 191, 193]))]
    elif ranks in (8, 16, 32, 64) and (experts, topk) == (384, 6) and routes in (24 * local, 32 * local):
        # Stay within the ring. Alternate full 16-row stripes with partial
        # and empty ones, including an expert spilling into a second tile.
        height = 64 if local == 6 else 48
        edges = [15, 16, 17, 31, 65] if local == 6 else [15, 16, 17, 31, 32, 33, 47, 48, 49]
        rest = local - len(edges)
        rows, extra = divmod(routes - sum(edges), rest)
        edges.extend(rows + (e < extra) for e in range(rest))
        cases = [(f'm{height}_even_edges', ([routes // local] * local, edges))]
    else:
        return

    j = torch.arange(routes, device='cuda').view(tokens, topk) + rank * routes
    for name, counts in cases:
        inputs = []
        for v, (x, _, _, weights, dense) in enumerate(variants):
            # Each block of EP consecutive slots visits every owner once.
            # The six slots of a token are distinct. Rotate owners in B.
            expert = torch.tensor([e for e, n in enumerate(counts[v]) for _ in range(n)], device='cuda')
            ids = ((j + 7 * v) % ranks) * local + expert[j // ranks]
            inputs.append((x, None, ids, weights, dense))
        yield name, inputs, height


def _expected_dispatch(workspace, tokens, height):
    # Predict (stripe groups, CTAs) for the DSV4.1-Flash readiness cases.
    # The device trace must not supply the expected number of exit tickets.
    local = workspace.layout.local_experts
    shared = workspace.num_shared_experts
    groups = height // 16
    if height == 160 or (height == 96 and local <= 32):
        return groups, 4 * workspace._plan.dispatch_units
    if height == 192:
        return 6, 8
    if height == 48 and tokens <= 64:
        return groups, 4
    if workspace.dispatch_ces == 1 and (height == 32 or height == 48):
        return groups, 3 * workspace._plan.dispatch_units
    if height <= 48:
        return groups, min(8, 2 * workspace._plan.dispatch_units)
    return groups, 8


def _stripes_ready(workspace, tokens, tiles, routes, height):
    q = workspace._role_meta[:16].cpu().tolist()
    groups, blocks = _expected_dispatch(workspace, tokens, height)
    if q[2] != tiles or q[7] != routes or workspace._placement[21].item() != blocks:
        return False
    if not tiles:
        # Empty owners leave slots untouched. Each pull CTA still claims an exit ticket.
        return q[8] == q[9] == q[15] == 0 and q[14] == blocks
    ring = workspace._ring_rows // height
    reuse = tiles > ring
    # On wrap each warp claims individual rows and one exit ticket. Otherwise
    # a CTA claims stripe groups until it receives an exit ticket.
    pulls = routes + blocks * 16 if reuse else tiles * groups + blocks
    narrow_m32 = _compact(workspace.layout, workspace.intermediate_hidden) and workspace.layout.local_experts > 8
    deep = use_deep_pipeline(workspace.layout, workspace.intermediate_hidden, bool(workspace.num_shared_experts))
    width = (128 if (height == 192 or (narrow_m32 and height == 32)) else
             512 if (height == 32 and not deep and workspace.hidden % 512 == 0 and (2 * workspace.intermediate_hidden) % 512 == 0) else 256)
    w1 = 2 * workspace.intermediate_hidden // width
    w2 = workspace.hidden // width
    if not (q[14] == pulls and q[8] >= tiles * w1 and q[15] > tiles * w2 and q[9] == tiles):
        return False

    # Each reuse toggles the W1 bits. Pull and retirement counters accumulate.
    # Placement tracing counts W1 even without reuse. Only reuse retires W2.
    slots = min(tiles, ring)
    visits = [1 + (tiles - 1 - slot) // ring for slot in range(slots)]
    words = (workspace.intermediate_hidden // 64 + 31) // 32
    mask = [min(32, max(0, w1 - 32 * i)) for i in range(words)]
    full = [-1 if bits == 32 else (1 << bits) - 1 for bits in mask]
    return (workspace._tile_ready[:slots].tolist() == [n * height for n in visits]
            and workspace._retired[:2 * slots].view(-1, 2).tolist()
            == [[n * w1, n * w2 if reuse else 0] for n in visits]
            and workspace._finished_first[:slots * words].view(-1, words).tolist()
            == [full if n % 2 else [0] * words for n in visits])


def check_alternating(args, group, shared):
    geometry = MODEL_PRESETS[args.model]
    report = _check_geometry(args, group, shared, geometry)
    if group.size() == 8 and args.num_tokens == 128 and report['dispatch_ces'] == 1:
        # Keep the default EP8 check and reproduce the EP64 six-expert queue in CI.
        h, i, _, topk = geometry
        extra = _check_geometry(args, group, shared, (h, i, group.size() * topk, topk))
        report['results'].extend(extra['results'])
        report['checked_cases_per_rank'] = len(report['results'])
        report['min_reference_separation'] = min(report['min_reference_separation'], extra['min_reference_separation'])
    return report


def _check_geometry(args, group, shared, geometry):
    import deep_gemm

    rank, ranks, tokens = group.rank(), group.size(), args.num_tokens
    _, _, _, routed, dense = workload(rank, ranks, args.capacity, geometry,
                                       shared_fp8_fp8_ptpc=shared, weight_seed=args.seed + rank * 104729)
    ref = cases.ReferenceMoE(deep_gemm, *routed[0], *routed[1], rank, ranks)
    dense_ref = FP8FP8PTPCSharedExpert(deep_gemm, *dense, args.capacity) if shared else None
    w1, w2 = cases.transform(*routed)
    s1, s2 = cases.transform(*dense) if shared else (None, None)
    inputs = [_ab_input(tokens, rank, ranks, geometry, args.seed, v, shared) for v in range(2)]
    output = torch.empty((tokens, geometry[0]), dtype=torch.bfloat16, device='cuda')
    routed_inputs = tuple(torch.empty_like(t) for t in (output, inputs[0][2], inputs[0][3]))
    workspace = make_workspace(group, args.capacity, geometry, cases=cases,
                               shared_fp8_fp8_ptpc=shared)
    weights = (w1, w2, s1, s2)
    addresses = _addresses(workspace, output, weights, *routed_inputs)
    scratch = _sp_scratch(workspace, tokens)
    graph = None

    def launch():
        cases.decode(output, w1, w2, workspace,
                     routed_inputs=routed_inputs,
                     activation_clamp=args.clamp, shared_l1_weights=s1, shared_l2_weights=s2)

    results = []
    separations = []
    try:
        for name, variants, height in _routing_cases(inputs, rank, ranks, geometry, tokens, workspace):
            references, credits = [], []
            for x, _, *routes in variants:
                references.append(_ab_reference(ref, dense_ref, (*cases.quantize(x), *routes), ranks, args.clamp))
                if height is not None:
                    counts = ref.counts.tolist()
                    tiles = sum((n + height - 1) // height for n in counts)
                    credits.append((tiles, sum(counts), height))
            # Reference work varies by rank. Finish it before the first
            # distributed launch, without changing the replay loop.
            torch.cuda.synchronize()
            dist.barrier(group)
            separations.append(_check_ab_references(
                group, name, variants, references, workspace, launch, output, scratch, routed_inputs=routed_inputs))

            stage(workspace, *variants[0], routed_inputs=routed_inputs)
            torch.cuda.synchronize()
            dist.barrier(group)
            if args.mode == 'graph' and graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    launch()
            for replay in range(args.replays + 1):
                v = replay % 2
                stage(workspace, *variants[v], routed_inputs=routed_inputs)
                _poison_outputs(output, *scratch)
                if graph is None:
                    launch()
                else:
                    graph.replay()
                current = _max_abs_error(output, references[v].output)
                previous = _max_abs_error(output, references[1 - v].output)
                fixed = _addresses(workspace, output, weights, *routed_inputs) == addresses
                finite = bool(torch.isfinite(output).all())
                # Reduce worst-case evidence. A stale result on any rank fails the entire replay.
                exact, routed_ok, shared_ok = _ab_matches(workspace, output, *references[v])
                credits_ok = height is None or _stripes_ready(workspace, tokens, *credits[v])
                ok = finite and fixed and exact and routed_ok and shared_ok and credits_ok
                info = torch.tensor([ok, fixed, finite, -current, previous, routed_ok, shared_ok, credits_ok],
                                    dtype=torch.float64, device='cpu')
                dist.all_reduce(info, op=dist.ReduceOp.MIN, group=group)
                results.append(dict(routing=name, num_experts=geometry[2], step=replay - 1, variant='AB'[v],
                                    passed=bool(info[0]),
                                    addresses_unchanged=bool(info[1]), finite=bool(info[2]),
                                    routed_exact=bool(info[5]), shared_exact=bool(info[6]),
                                    credits_ok=bool(info[7]) if height is not None else None,
                                    current_max_abs=abs(float(info[3])), min_previous_max_abs=float(info[4])))
                if not info[0]:
                    raise AssertionError(f'Readiness replay {replay} failed: {results[-1]}')
        return dict(model=args.model, ranks=ranks, shared_expert=shared, routed_precision=cases.PRECISION,
                    dispatch_ces=workspace.dispatch_ces,
                    tokens_per_rank=tokens, readiness_mode=args.mode, readiness_steps=args.replays,
                    eager_repeats_per_variant=EAGER_REPEATS_PER_VARIANT,
                    min_reference_separation=min(separations), seed=args.seed,
                    checked_cases_per_rank=len(results), all_pass=True, results=results)
    finally:
        graph = None
        workspace.destroy()
