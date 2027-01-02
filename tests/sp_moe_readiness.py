"""Fixed-address A/B readiness for the W4A8 routed and fused SE paths."""

import torch
import torch.distributed as dist

from . import sp_moe_cases as cases
from .common import (
    EAGER_REPEATS_PER_VARIANT, FP8FP8PTPCSharedExpert, MODEL_PRESETS, make_workspace,
    _ab_input, _ab_matches, _ab_reference, _addresses, _check_ab_references, _compact_scales,
    _max_abs_error, _poison_outputs, _sp_scratch, stage, workload,
)


def _exercise_weight_range(routed):
    # Cover all E2M1 codes in both nibbles across four adjacent K32 groups
    # with distinct scales. Repeat in every expert to cover single-token cases.
    for (weight, scales), low in zip(routed, (113, 115)):
        device = weight.device
        codes = torch.arange(16, device=device)
        stripe = (codes | ((15 - codes) << 4)).to(torch.uint8)
        exponents = torch.tensor([low, 120, 122, low + 26], dtype=torch.uint8, device=device)
        # Keep the full tensor within the exact 26-step rebasing window.
        scales.clamp_(low, low + 26)
        weight[:, :4, :64] = stripe.repeat(4)
        scales[:, :4, :4] = torch.stack([exponents.roll(i) for i in range(4)])


def _weight_formats(routed):
    _compact_scales(routed)
    for weight, _ in routed:
        weight[0, 0, :16].zero_()
    compact = cases.transform(*routed)
    # Widen just one stripe to 4 steps. Its changed K32 group is all
    # zero, so the exact same reference covers both representations.
    for _, scales in routed:
        scales[0, 0, 0] = 123
    full = cases.transform(*routed)
    if not all(cases.scale_layout_matches(pair, span)
               for weights, span in ((compact, 3), (full, 4)) for pair in weights):
        raise AssertionError('Unexpected W4A8 representation at the 3/4-step boundary')
    return compact, full


def check_alternating(args, group, shared):
    import deep_gemm

    rank, ranks, tokens = group.rank(), group.size(), args.num_tokens
    geometry = MODEL_PRESETS[args.model]
    _, _, _, routed, dense = workload(rank, ranks, args.capacity, geometry,
                                       shared_fp8_fp8_ptpc=shared, weight_seed=args.seed + rank * 104729)
    _exercise_weight_range(routed)
    ref = cases.ReferenceMoE(deep_gemm, *routed[0], *routed[1], rank, ranks)
    dense_ref = FP8FP8PTPCSharedExpert(deep_gemm, *dense, args.capacity) if shared else None
    w1, w2 = cases.transform(*routed)
    if (w1[1], w2[1]) != (0.5, 2.0):
        raise AssertionError('Expected opposite W1 and W2 exponent shifts')
    s1, s2 = cases.transform(*dense) if shared else (None, None)
    variants = [_ab_input(tokens, rank, ranks, geometry, args.seed, v, shared) for v in range(2)]
    output = torch.empty((tokens, geometry[0]), dtype=torch.bfloat16, device='cuda')
    workspace = make_workspace(group, args.capacity, geometry, cases=cases,
                               shared_fp8_fp8_ptpc=shared)
    weights = (w1, w2, s1, s2)
    routed_inputs = tuple(torch.empty_like(t) for t in (output, variants[0][2], variants[0][3]))
    addresses = _addresses(workspace, output, weights, *routed_inputs)
    scratch = _sp_scratch(workspace, tokens)
    graph = None

    def launch(up=w1, down=w2):
        cases.decode(output, up, down, workspace,
                     routed_inputs=routed_inputs, activation_clamp=args.clamp, shared_l1_weights=s1, shared_l2_weights=s2)

    results = []
    try:
        references = [_ab_reference(ref, dense_ref, (*cases.quantize(x), *routes), ranks, args.clamp)
                      for x, _, *routes in variants]
        separation = _check_ab_references(
            group, 'rank_zero', variants, references, workspace, launch, output, scratch, routed_inputs=routed_inputs)

        stage(workspace, *variants[0], routed_inputs=routed_inputs)
        torch.cuda.synchronize()
        dist.barrier(group)
        if args.mode == 'graph':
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
            ok = finite and fixed and exact and routed_ok and shared_ok
            info = torch.tensor([ok, fixed, finite, -current, previous, routed_ok, shared_ok],
                                dtype=torch.float64, device='cpu')
            dist.all_reduce(info, op=dist.ReduceOp.MIN, group=group)
            results.append(dict(routing='rank_zero', step=replay - 1, variant='AB'[v], passed=bool(info[0]),
                                addresses_unchanged=bool(info[1]), finite=bool(info[2]),
                                routed_exact=bool(info[5]), shared_exact=bool(info[6]),
                                current_max_abs=abs(float(info[3])), min_previous_max_abs=float(info[4])))
            if not info[0]:
                raise AssertionError(f'Readiness replay {replay} failed: {results[-1]}')

        graph = None
        stage(workspace, *variants[0], routed_inputs=routed_inputs)
        compact, full = _weight_formats(routed)
        for legacy_up in (
            (compact[0][0][:, :-128].contiguous(), compact[0][1]),
            (full[0][0].flatten(-2).contiguous(), full[0][1]),
        ):
            try:
                launch(up=legacy_up, down=compact[1])
            except ValueError as exc:
                if 'Legacy W4A8' not in str(exc):
                    raise
            else:
                raise AssertionError('W4A8 decode accepted legacy v1 packed weight shape')
        ref = cases.ReferenceMoE(deep_gemm, *routed[0], *routed[1], rank, ranks)
        expected = ref(*cases.quantize(variants[0][0]), *variants[0][2:4], [tokens] * ranks, clamp=args.clamp)
        shared_output = references[0].shared
        if shared:
            expected = expected + shared_output
        exact = True
        for up in (compact[0], full[0]):
            for down in (compact[1], full[1]):
                _poison_outputs(output, *scratch)
                launch(up, down)
                exact &= all(_ab_matches(workspace, output, expected, ref.slots, shared_output))
        passed = torch.tensor(int(exact), device='cpu')
        dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=group)
        if not passed:
            raise AssertionError('W4A8 compact/full projection mismatch')
        return dict(model=args.model, ranks=ranks, shared_expert=shared, routed_precision=cases.PRECISION,
                    tokens_per_rank=tokens, readiness_mode=args.mode, readiness_steps=args.replays,
                    eager_repeats_per_variant=EAGER_REPEATS_PER_VARIANT,
                    min_reference_separation=separation, seed=args.seed,
                    checked_cases_per_rank=len(results), all_pass=True, results=results)
    finally:
        graph = None
        workspace.destroy()
