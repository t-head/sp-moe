"""W4A8 routed tile widths and ring capacity."""

import os

from ...layout.sp_moe import align


TILE_HEIGHTS = (16, 32, 48, 64, 80, 96, 128, 192)


def compact_decode(layout, intermediate):
    return (layout.ranks in (8, 16, 32, 64) and layout.local_experts <= 64 and layout.topk <= 8
            and layout.hidden % 1024 == 0 and intermediate % 256 == 0)


def get_dispatch_ces(layout, intermediate):
    requested = os.environ.get('SP_MOE_DISPATCH_CES')
    if requested is not None:
        if not 1 <= int(requested) < 18:
            raise ValueError('SP_MOE_DISPATCH_CES must reserve at least one CE for each role')
        return int(requested)
    # FP8 pulls carry a byte per channel and pack BF16 input on the same
    # partition. Reserve a third CE for the widest and sparsest expert sets.
    if compact_decode(layout, intermediate) and not 8 < layout.local_experts <= 32:
        return 3
    return 2


def _ceil_div(n, d):
    return (n + d - 1) // d


def get_ring_tokens(layout, intermediate, routed_blocks):
    widths = (128 if m == 16 else 256 for m in TILE_HEIGHTS)
    # Allow for padding a balanced batch, up to one extra tile per
    # expert or one batch. A wrapped queue cannot use the SE refill grid.
    batch = layout.capacity * layout.topk
    rows = batch + min(batch, layout.local_experts * (max(TILE_HEIGHTS) - 1))
    for m, width, workers in zip(TILE_HEIGHTS, widths, routed_blocks, strict=True):
        # The fixed ABI reserves the M80 slot even for non-compact routing.
        if m == 80 and not compact_decode(layout, intermediate):
            continue
        if workers <= 0:
            raise RuntimeError('invalid routed grid size')
        # Size the narrow N128 grid for its largest receive slot.
        if m == 16:
            m = 48
        n1, n2 = 2 * intermediate // width, layout.hidden // width
        tiles = _ceil_div(layout.max_routes, m) + layout.local_experts
        waves = _ceil_div(tiles * n1, workers)
        warmup = min(waves, max(_ceil_div(_ceil_div(workers, n2) * n1, workers),
                               _ceil_div(n1 + (tiles - 1) * max(n1 - n2, 0), workers) + 1))
        live = _ceil_div(min(warmup * workers, tiles * n1), n1)
        live += _ceil_div(tiles * max(n2 - n1, 0), n2) + _ceil_div(workers, min(n1, n2))
        rows = max(rows, m * min(tiles, live))
    rows = align(rows, 1920)
    if not 0 < rows < 1 << 31:
        raise OverflowError('invalid SP MoE ring capacity')
    return rows
