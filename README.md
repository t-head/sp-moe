# SP (Separate Partitions) MoE

SP MoE accelerates mixture-of-experts inference with low-precision decode and real-time load balance for Sail PPUs.

SP MoE assigns token dispatch and expert computation to separate compute engine partitions. As soon as a tile is ready, a thread block can start computing it while other tokens are still in transit. Blocks that finish early can claim pending tiles from a shared queue on the same PPU.

All three operators ship in one Python wheel and JIT-compile their kernels on first use.

See the [accuracy and performance guide](docs/README.md) for reference checks, readiness tests and benchmarks.

## Operator overview

Both operators use MXFP4 routed weights, apply SwiGLU and write BF16 results. The diagrams show how dispatch, routed computation and an optional W8A8 shared expert overlap. The runtime uses `hggcFuncAttributeDispatchMask` to assign dispatch and the main routed computation to disjoint sets of compute engines. In compact configurations, the dispatch partition can pick up pending routed GEMM tiles once dispatch finishes. The shared expert runs on its own stream within the compute partition. After the local streams join, Combine waits for the expert owners selected by each token.

**`fp8_fp4_sp_moe`** runs W4A8 routed experts with one FP32 activation scale per token. Dispatch can quantize BF16 inputs on the source rank before publishing routes. The routed kernel expands MXFP4 weights to E5M2 for E4M3 × E5M2 matrix multiplication. W1 quantizes each complete BF16 SwiGLU row to FP8 for W2. Combine applies the routing weights to the returned rows and accumulates in FP32.

![W4A8 dispatch, routed and shared expert computation, and Combine](assets/fp8_fp4_sp_moe.png)

**`fp4_fp4_sp_moe`** runs W4A4 routed experts with one UE8M0 activation scale per 32 values. Dispatch can pack BF16 inputs on the source rank before publishing routes. With compact routing, routed compute blocks help pack inputs while waiting for routing metadata. W1 quantizes FP32 SwiGLU results to MXFP4 in groups of 32. W2 consumes each fragment as it becomes ready. Combine weights the returned BF16 rows and accumulates in FP32.

![W4A4 dispatch, routed and shared expert computation, and Combine](assets/fp4_fp4_sp_moe.png)

**`fp8_fp8_sp_moe`** runs W8A8 (E4M3 × E4M3) routed experts and optional fused W8A8 shared experts in either PTPC (`quantization='channelwise'` / `'ptpc'`, per-token activation scales × per-channel weight scales) or Blockwise (`quantization='blockwise'`, 1×128 activation scales × 128×128 weight scales) quantization. In blockwise mode, W1 fuses SwiGLU and 1×128 FP8 requantization in-CTA without an intermediate BF16 round-trip. An optional `shared_quantization` parameter allows matching or mixing routed and shared-expert quantization modes.

## Quick start

### Requirements

- Linux with Sail PPUs that support the PPU 1.5 architecture
- Sail SDK 2.2.0
- PyTorch for Sail
- Python 3.10 or later
- A C++17 compiler
- Direct peer memory access across all participating ranks

The validated package versions are pinned in [requirements.txt](requirements.txt).

### Installation

Activate the Sail SDK, configure the Sail package index and run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
bash build.sh
python -m pip install --force-reinstall --no-deps dist/*.whl
```

`build.sh` uses `python` from `PATH`, replaces `build/`, `dist/` and `sp_moe.egg-info/`, and builds the host extension in place. The wheel includes both operators and the device headers used by `hgcc`. Rebuild the extension after changing the host sources or shared layout headers.

## Interfaces

The public entry points are exported from `sp_moe`. Use the workspace, weight transform and decode function for the same routed precision.

| Interface | Purpose |
| --- | --- |
| `SPSymmBuffer` | Own W4A8 input views, peer addresses, streams and workspace storage. |
| `fp8_fp4_sp_moe` | Write W4A8 routed output and the optional shared expert contribution into `y`. |
| `get_symm_buffer_for_sp_moe` | Allocate and rendezvous the W4A8 workspace across ranks. |
| `transform_weights_for_sp_moe` | Pack routed MXFP4 or shared FP8 weights for W4A8 decode. |
| `FP4SPSymmBuffer` | Own W4A4 input views, peer addresses, streams and workspace storage. |
| `fp4_fp4_sp_moe` | Write W4A4 routed output and the optional shared expert contribution into `y`. |
| `get_symm_buffer_for_fp4_sp_moe` | Allocate and rendezvous the W4A4 workspace across ranks. |
| `transform_weights_for_fp4_sp_moe` | Pack routed MXFP4 or shared FP8 weights for W4A4 decode. |
| `FP8SPSymmBuffer` | Own W8A8 (PTPC or blockwise) input views, peer addresses, streams and workspace storage. |
| `fp8_fp8_sp_moe` | Write W8A8 routed output and the optional fused W8A8 PTPC or blockwise shared expert contribution into `y`. |
| `get_symm_buffer_for_fp8_sp_moe` | Allocate and rendezvous the W8A8 workspace (`quantization`, optional `shared_quantization`). |
| `transform_weights_for_fp8_sp_moe` | Pack routed or shared E4M3 weights for W8A8 PTPC or blockwise decode. |

### Input contract

Let `H` and `I` be the hidden and intermediate sizes, `E` the total number of routed experts, `P` the number of ranks and `T = y.shape[0]` the local token count. Each rank owns `E / P` experts.

| Tensor | Shape | Type |
| --- | --- | --- |
| `buffer.x[:T]` for W4A8 | `[T, H]` | `torch.float8_e4m3fn` |
| `buffer.x_sf[:T]` for W4A8 | `[T, 1]` | `torch.float32` |
| `buffer.x[:T]` for W4A4 | `[T, H / 2]` | `torch.uint8`, two E2M1 values per byte |
| `buffer.x_sf[:T]` for W4A4 | `[T, H / 32]` | `torch.uint8`, UE8M0 scales |
| `buffer.x[:T]` for W8A8 | `[T, H]` | `torch.float8_e4m3fn` |
| `buffer.x_sf[:T]` for W8A8 | `[T, 1]` (PTPC) or `[T, H / 128]` (blockwise) | `torch.float32` |
| `buffer.topk_idx[:T]` | `[T, topk]` | `torch.int64`, global expert IDs |
| `buffer.topk_weights[:T]` | `[T, topk]` | `torch.float32` |
| `buffer.shared_x[:T]` (optional) | `[T, H]` | `torch.float8_e4m3fn` |
| `buffer.shared_x_sf[:T]` (optional) | `[T, 1]` (PTPC) or `[T, H / 128]` (W8A8 blockwise SE) | `torch.float32` |
| `y` | `[T, H]` | Contiguous `torch.bfloat16` |
| `cumulative_local_expert_recv_stats` (optional) | `[E / P]` | Contiguous `torch.int32`, zero before a new accumulation interval |

Use `recipe=(1, 1, 32)` and `activation='swiglu'`. For W4A8, `fast_math=True` uses native reciprocals for routed FP8 requantization and `False` uses FP32 division. W4A4 SwiGLU is independent of `fast_math`. Set `activation_clamp` to a nonnegative Python number within the finite FP32 range, or use `None` to disable clipping. Decode writes into `y` and returns `None`. It rejects tensors with the PyTorch negative view bit set.

Pass W1 (gate followed by up) and W2 (down) to the weight transform as `(values, scales)` pairs. For the logical shape `[N, K]`, W1 uses `[2 * I, H]` and W2 uses `[H, I]`. Pack each projection once and pass the returned pairs unchanged to decode. Keep packed data 16-byte aligned and shared weight scales 8-byte aligned.

| Weight | Values | Scales |
| --- | --- | --- |
| Routed MXFP4 | `uint8 [E / P, N, K / 2]` | `uint8 [E / P, N, K / 32]`, UE8M0 |
| Shared FP8 | `float8_e4m3fn [N, K]` | `float32 [N, 1]`, one scale per output channel |
| W8A8 PTPC (routed / shared) | `float8_e4m3fn [[E / P,] N, K]` | `float32 [[E / P,] N, 1]`, per output channel |
| W8A8 Blockwise (routed / shared) | `float8_e4m3fn [[E / P,] N, K]` | `float32 [[E / P,] N / 128, K / 128]`, 128×128 blocks |

The transform chooses the scale layout independently for W1 and W2. A packed N128 stripe contains 64 gate channels and their 64 matching up channels for W1, or 128 output channels for W2. When every stripe spans at most three exponent steps across K, the transform stores two-bit offsets from each stripe's minimum. Otherwise it stores full exponent bytes. W4A8 accepts UE8M0 codes from 1 through 254 with an exponent spread of at most 26 per projection.

Allocate the same `num_max_tokens_per_rank` on every rank. All ranks, including those with zero tokens, must call decode in the same order. Each rank supplies its own token count through `y.shape[0]`, which must not exceed the workspace capacity.

### Routed experts

Initialize the process group and select the local PPU before allocation. This W4A8 example assumes prequantized activations and weights. Stage the first `T` rows before every decode step and reuse the packed weights and workspace.

```python
import torch
import sp_moe

buffer = sp_moe.get_symm_buffer_for_sp_moe(group, E, capacity, topk, H, I)
w1, w2 = sp_moe.transform_weights_for_sp_moe(l1_weights, l2_weights)
T = x_fp8.shape[0]
y = torch.empty((T, H), dtype=torch.bfloat16, device=x_fp8.device)

buffer.x[:T].copy_(x_fp8)
buffer.x_sf[:T].copy_(x_sf)
buffer.topk_idx[:T].copy_(topk_idx)
buffer.topk_weights[:T].copy_(topk_weights)
sp_moe.fp8_fp4_sp_moe(y, w1, w2, buffer)
```

### Fused shared experts

Set `num_shared_experts=1` at allocation and pack the shared weights separately. The W8A8 shared expert uses per-token activation scales and per-channel weight scales (PTPC) for both routed precisions. Stage its FP8 input and scale independently of the routed inputs.

```python
se_buffer = sp_moe.get_symm_buffer_for_sp_moe(
    group, E, capacity, topk, H, I, num_shared_experts=1,
)
sw1, sw2 = sp_moe.transform_weights_for_sp_moe(shared_l1_weights, shared_l2_weights)

se_buffer.x[:T].copy_(x_fp8)
se_buffer.x_sf[:T].copy_(x_sf)
se_buffer.topk_idx[:T].copy_(topk_idx)
se_buffer.topk_weights[:T].copy_(topk_weights)
se_buffer.shared_x[:T].copy_(shared_x_fp8)
se_buffer.shared_x_sf[:T].copy_(shared_x_sf)
sp_moe.fp8_fp4_sp_moe(
    y, w1, w2, se_buffer,
    shared_l1_weights=sw1, shared_l2_weights=sw2,
)
```

For either precision, pass `routed_inputs=(hidden_states, topk_idx, topk_weights)` to quantize during dispatch. All three tensors must be contiguous on the workspace device. Use 16-byte-aligned BF16 hidden states of shape `[T, H]`, int64 expert IDs and FP32 weights of shape `[T, topk]`. Dispatch writes the packed activations and scales into `buffer.x` and `buffer.x_sf`. The operator reads the supplied routes directly. Keep the tensors alive until decode completes and across graph replays. None of the three inputs may overlap the active rows of `buffer.x` or `buffer.x_sf`. In both input modes, `y` must not overlap the active route IDs or weights.

```python
# W4A8 with SPSymmBuffer
sp_moe.fp8_fp4_sp_moe(y, w1, w2, buffer, routed_inputs=(hidden_states, topk_idx, topk_weights))

# W4A4 with FP4SPSymmBuffer
sp_moe.fp4_fp4_sp_moe(y, w1, w2, buffer, routed_inputs=(hidden_states, topk_idx, topk_weights))

# W8A8 with FP8SPSymmBuffer (quantization='ptpc' or 'blockwise', optional shared_quantization)
w8_buf = sp_moe.get_symm_buffer_for_fp8_sp_moe(
    group, E, capacity, topk, H, I,
    num_shared_experts=1, quantization='ptpc',  # or 'blockwise'
)
w8_w1, w8_w2 = sp_moe.transform_weights_for_fp8_sp_moe(l1_weights, l2_weights, quantization='ptpc')
w8_sw1, w8_sw2 = sp_moe.transform_weights_for_fp8_sp_moe(shared_l1_weights, shared_l2_weights, quantization='ptpc')
w8_buf.shared_x[:T].copy_(shared_x_fp8)
w8_buf.shared_x_sf[:T].copy_(shared_x_sf)
sp_moe.fp8_fp8_sp_moe(
    y, w8_w1, w8_w2, w8_buf,
    shared_l1_weights=w8_sw1, shared_l2_weights=w8_sw2,
    routed_inputs=(hidden_states, topk_idx, topk_weights),
)
```

If the activations are already packed, stage all four routed input views in the table and omit `routed_inputs`. Both paths use the same staged FP8 shared expert inputs and shared weights when SE is enabled.

Allocate workspaces outside graph capture. Serialize staging and decode on ordered streams, warm up before capture and keep all captured tensors alive. After the last use, call `destroy()` on each workspace on all ranks before destroying the process group.

## Configuration

The [Python JIT](sp_moe/runtime/jit.py) specializes the [device kernels](sp_moe/include/sp_moe) for the routed precision, model dimensions, expert parallelism and partition size. Each process queries `hgcc --version` once on first use and reuses loaded kernels. The disk cache groups kernels by operator, compiler version, flags, generated source and the contents of transitively included `<sp_moe/...>` headers. Each entry contains `kernel.cu` and `kernel.so` under `~/.cache/sp_moe/` by default. Calls on the same workspace reuse the compiled module across token counts. Compact W4A4 workspaces with at most eight local experts select a deeper pipeline only when configured without a shared expert. Each routed GEMM pipeline lives in its precision-specific implementation. Editing one of those headers invalidates only its own JIT entry. Shared instruction and dense FP8 header changes invalidate both. The runtime selects which kernels to launch for each call. Each decode makes one call to the [C++ extension](csrc/python_api.cpp) to validate arguments, assemble launch parameters and submit the kernels.

Restart the process after editing SP MoE headers. If external headers or the toolchain change without a change in the reported compiler version, restart with a fresh `cache_dir` or clear the affected cache entries first.

| Environment variable | Default | Effect |
| --- | --- | --- |
| `SP_MOE_USE_LOCAL_VERSION` | `1` | Include the SDK version and local revision in the wheel version. Use `0` for the public version. |
| `SP_MOE_HGCC` | SDK `bin/hgcc`, then `PATH` | Select the Sail compiler. The SDK root defaults to `PPU_SDK`, then `PPU_HOME`, then `/usr/local/PPU_SDK`. |
| `SP_MOE_DISPATCH_CES` | W4A8 uses `2` or `3`. W4A4 uses `1` for compact dispatch and `2` otherwise. | Override the number of compute engines reserved for dispatch before workspace allocation. |
| `SP_MOE_SHOW_OCCUPANCY` | `0` | Print the partition masks and minimum CU counts at setup on rank zero. Each host submission reports the routed, shared and helper grid sizes and the helper budget. For W4A8 with a shared expert, compact dispatch and more than 32 local experts, the budget also uses the CU IDs sampled during SiLU initialization. |
| `SP_MOE_VERIFY_MASK` | `0` | Check compute unit placement at teardown and report whether any live transfer observed a completed W1 tile before publishing readiness. |

## License

SP MoE is released under the [MIT License](LICENSE).

## Acknowledgments

SP MoE draws inspiration from [DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer). We thank their developers for their open-source contributions.

## Citation

If you use SP MoE in your research, please cite the project using this BibTeX entry.

```bibtex
@misc{spmoe2026,
  title = {{SP MoE} accelerates mixture-of-experts inference with low-precision decode and real-time load balance for {Sail PPUs}.},
  author = {{Alibaba Group} and {T-Head (Shanghai) Semiconductor Co., Ltd.}},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/t-head/sp-moe}},
}
```
