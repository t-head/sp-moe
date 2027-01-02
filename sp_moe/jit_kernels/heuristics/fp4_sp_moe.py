"""W4A4 routed tile widths and ring capacity."""

import os

from ...layout.fp4_sp_moe import align


TILE_HEIGHTS = (16, 32, 48, 64, 96, 128, 192)


def _compact(layout, intermediate):
    return (layout.ranks in (8, 16, 32, 64) and layout.local_experts <= 64 and layout.topk <= 8
            and layout.hidden % 1024 == 0 and intermediate % 256 == 0)


def use_deep_pipeline(layout, intermediate, shared):
    # Extra AIU stages hide latency on short queues but can displace shared-expert CTAs.
    return not shared and layout.local_experts <= 8 and _compact(layout, intermediate)


def use_split_m96(layout, intermediate, shared):
    # Only these routed-only workspaces need a different M96 kernel.
    return not shared and layout.local_experts > 8 and _compact(layout, intermediate)


def get_dispatch_ces(layout, intermediate):
    requested = os.environ.get('SP_MOE_DISPATCH_CES')
    if requested is not None:
        if not 1 <= int(requested) < 18:
            raise ValueError('SP_MOE_DISPATCH_CES must reserve at least one CE for each role')
        return int(requested)
    return 1 if _compact(layout, intermediate) else 2


def _ceil_div(n, d):
    return (n + d - 1) // d


def get_ring_tokens(layout, intermediate, routed_blocks, deep_pipeline):
    compact = _compact(layout, intermediate)
    narrow_m32 = compact and layout.local_experts > 8
    wide = not deep_pipeline and layout.hidden % 512 == 0 and 2 * intermediate % 512 == 0
    widths = (128 if m == 16 or (m == 192 and not compact) or (m == 32 and narrow_m32)
              else 512 if m == 32 and wide else 256 for m in TILE_HEIGHTS)
    rows = 0
    for m, width, workers in zip(TILE_HEIGHTS, widths, routed_blocks, strict=True):
        if workers <= 0:
            raise RuntimeError('invalid routed grid size')
        # Size each grid for its actual receive slot height.
        if m == 16:
            m = 64
        elif compact and m == 192:
            m = 160
        n1, n2 = 2 * intermediate // width, layout.hidden // width
        tiles = _ceil_div(layout.max_routes, m) + layout.local_experts
        waves = _ceil_div(tiles * n1, workers)
        warmup = min(waves, max(_ceil_div(_ceil_div(workers, n2) * n1, workers),
                               _ceil_div(n1 + (tiles - 1) * max(n1 - n2, 0), workers) + 1))
        live = _ceil_div(min(warmup * workers, tiles * n1), n1)
        live += _ceil_div(tiles * max(n2 - n1, 0), n2) + _ceil_div(workers, min(n1, n2))
        balanced = _ceil_div(layout.capacity * layout.topk, m) + layout.local_experts
        rows = max(rows, m * min(tiles, max(live, balanced)))
    rows = align(rows, 1920)
    if not 0 < rows < 1 << 31:
        raise OverflowError('invalid SP MoE ring capacity')
    return rows
