"""W4A8 SP MoE public API."""

from ..runtime.sp_moe import SPSymmBuffer


def get_symm_buffer_for_sp_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        activation='swiglu', num_shared_experts=0, *, cache_dir=None, shared_fp8_fp8_ptpc=None) -> SPSymmBuffer:
    """Allocate a W4A8 workspace outside graph capture."""
    return SPSymmBuffer(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        activation, num_shared_experts, cache_dir=cache_dir,
        shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc)


def fp8_fp4_sp_moe(y, l1_weights, l2_weights, sym_buffer,
                   cumulative_local_expert_recv_stats=None, recipe=(1, 1, 32),
                   activation='swiglu', activation_clamp=None, fast_math=True,
                   shared_l1_weights=None, shared_l2_weights=None, shared_recipe=None, *,
                   routed_inputs=None) -> None:
    """Run W4A8 decode with an optional W8A8 PTPC shared expert.

    Pass (BF16 hidden states, int64 top-k IDs, FP32 weights) as routed_inputs
    to quantize per token during dispatch, or stage FP8 inputs in sym_buffer.
    Keep routed_inputs disjoint from the active rows of sym_buffer.x and
    sym_buffer.x_sf. In both modes, y must not overlap the active routes.
    `fast_math` selects native reciprocals for routed FP8 requantization.
    """
    if not isinstance(sym_buffer, SPSymmBuffer):
        raise TypeError('fp8_fp4_sp_moe requires SPSymmBuffer')
    if sym_buffer._plan is None:
        raise ValueError('expected a live SPSymmBuffer')
    sym_buffer._plan.decode(
        y, l1_weights, l2_weights, cumulative_local_expert_recv_stats, recipe, activation,
        activation_clamp, fast_math, shared_l1_weights, shared_l2_weights, shared_recipe,
        sym_buffer.shared_x, sym_buffer.shared_x_sf, routed_inputs)
