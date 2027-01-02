"""W8A8 (PTPC & Blockwise) SP MoE public API."""

from ..runtime.fp8_sp_moe import FP8SPSymmBuffer


def get_symm_buffer_for_fp8_sp_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        activation='swiglu', num_shared_experts=0, *, cache_dir=None,
        quantization='channelwise', shared_quantization=None,
        shared_fp8_fp8_ptpc=None) -> FP8SPSymmBuffer:
    """Allocate a W8A8 workspace outside graph capture.

    `quantization` selects 'channelwise' (default PTPC, alias 'ptpc') or 'blockwise'
    (1x128 activation scales x 128x128 weight scales). When `num_shared_experts=1`,
    `shared_quantization` defaults to `quantization`.
    """
    return FP8SPSymmBuffer(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        activation, num_shared_experts, cache_dir=cache_dir,
        quantization=quantization, shared_quantization=shared_quantization,
        shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)


def fp8_fp8_sp_moe(y, l1_weights, l2_weights, sym_buffer,
                   cumulative_local_expert_recv_stats=None,
                   activation='swiglu', activation_clamp=None, fast_math=True,
                   shared_l1_weights=None, shared_l2_weights=None, shared_recipe=None, *,
                   routed_inputs=None) -> None:
    """Run W8A8 (PTPC or Blockwise) decode with an optional fused W8A8 shared expert.

    Pass (BF16 hidden states, int64 top-k IDs, FP32 weights) as routed_inputs
    to quantize during dispatch, or stage FP8 inputs in sym_buffer.
    Keep routed_inputs disjoint from the active rows of sym_buffer.x and
    sym_buffer.x_sf. In both modes, y must not overlap the active routes,
    sym_buffer.x[:T], sym_buffer.x_sf[:T] or _returns[:T].
    """
    if not isinstance(sym_buffer, FP8SPSymmBuffer):
        raise TypeError('fp8_fp8_sp_moe requires FP8SPSymmBuffer')
    if sym_buffer._plan is None:
        raise ValueError('expected a live FP8SPSymmBuffer')
    sym_buffer._plan.decode(
        y, l1_weights, l2_weights, cumulative_local_expert_recv_stats, activation,
        activation_clamp, fast_math, shared_l1_weights, shared_l2_weights, shared_recipe,
        sym_buffer.shared_x, sym_buffer.shared_x_sf, routed_inputs)
