# SP MoE Accuracy and Performance

[Accuracy tests](#accuracy-tests) · [Benchmarks](#benchmarks) · [Test and benchmark configuration](#test-and-benchmark-configuration)

Follow the [installation guide](../README.md#installation) and run the commands below from the repository root. The [DSV4.1-Flash preset](../tests/common.py) defines the MoE layer dimensions, the default routed expert count and top-k. The tests and benchmarks generate synthetic activations, expert weights and routing data without loading a model checkpoint.

The test suite uses [DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) for the quantized reference and MegaMoE baseline. The parallel shared expert baseline also uses Sail Triton. Both packages are pinned in [requirements.txt](../requirements.txt) and are optional for inference. The DSV4.1-Flash results use DeepGEMM-for-sail revision `155623f`.

## Accuracy tests

Run `test` for the full suite or select `--case-category default`, `boundary` or `asymmetric`. The asymmetric suite pairs 0, 1 and 16 local tokens on rank 0 with 128 or 256 tokens on each other rank. For both precisions with and without SE, it also checks 1 versus 248, 255 and 256 tokens in both directions and alternates 128 and 256 tokens across ranks. An explicit `--capacity` filters built-in cases by their largest per-rank token count. Explicit token counts must fit the requested capacity.

Both precisions cover compact and full weight packets for W1 and W2, including mixed formats. The `run_se.sh` and `run_fp4_se.sh` runners add a fused W8A8 shared expert (SE) with per-token activation scales and per-channel weight scales (PTPC).

### W4A8

```bash
bash scripts/run.sh test --case-category default
bash scripts/run.sh test
bash scripts/run_se.sh test
bash scripts/run_se.sh readiness --num-tokens 256 --steps 200
```

The [W4A8 reference](../tests/sp_moe_cases.py) uses E4M3 × E5M2 with FP32 accumulation for W1. It rounds the SwiGLU result to BF16 before per-token FP8 quantization. The boundary cases exercise all four combinations of W1 and W2 weight formats at the first token counts that select M80, M96 and M192. M80 starts at 441 tokens per rank on EP8 and 221 on EP16. On EP16, the `expert_rows` cases fix the receive counts for the first six experts on each rank, even with `--mask` or repeated input replays. The JSON field `expert_rows` lists the target counts for even and odd ranks. Larger boundary cases use a separate workspace.

### W4A4

```bash
bash scripts/run_fp4.sh test
bash scripts/run_fp4.sh readiness --num-tokens 256 --steps 200
bash scripts/run_fp4_se.sh test
bash scripts/run_fp4_se.sh test --case-category asymmetric
bash scripts/run_fp4_se.sh readiness --num-tokens 256 --mode graph --steps 200  # EP8
bash scripts/run_fp4_se.sh readiness --num-tokens 128 --mode graph --steps 200  # EP16
```

W4A4 tests pass BF16 hidden states to [dispatch](../sp_moe/include/sp_moe/impls/fp4_fp4_sp_moe.cuh) and compare the resulting MXFP4 bytes and UE8M0 scales with the [independent input quantizer](../tests/fp4_sp_moe_cases.py). Both use MegaMoE's BF16 `amax / 6` rule for each group of 32 values. W4A4 requantizes the FP32 SwiGLU result to MXFP4 using the smallest power of two covering `max(amax, 1e-10) / 6`. The W4A4 boundary suite checks the M128 split with fixed per-expert row counts. It runs a nonempty case with external BF16 inputs and again with prepacked MXFP4 inputs on the same workspace. The JSON field `input_mode` identifies the path. For both precisions, the BF16 accuracy cases check the packed bytes after each eager call and graph replay, including unchanged sentinels beyond the active rows.

The shared-expert cases exercise ranks on both sides of the routed tile thresholds. With six local experts on EP64 and one dispatch CE, both W4A4 paths select M192 for 120–152 tokens per rank. The mixed 119/120 and 152/153 cases check both transitions. The shared expert chooses its tile height independently.

On EP8 the W4A4 boundary suites also use 48 experts and top-k 6 to cover the same transitions and the uniform 128-token case. On EP8 and EP16 the W4A4 shared-expert boundary suite also tests 14 routed experts per rank (112 and 224 total). With one dispatch CE, this configuration exercises the M192 and M256 shared tiles, the transition to three M128 shared tiles, and asymmetric inputs in both directions. The hidden dimensions and top-k stay fixed. The JSON field `num_experts` identifies the total routed expert count. The default boundary suite allocates separate workspaces for larger cases. An explicit `--capacity` skips cases above the limit.

### W8A8

```bash
bash scripts/run_fp8.sh test --quantization ptpc --asymmetric --mask --ab
bash scripts/run_fp8_se.sh test --quantization ptpc --asymmetric --mask --ab
bash scripts/run_fp8.sh test --quantization blockwise --asymmetric --mask --ab
bash scripts/run_fp8_se.sh test --quantization blockwise --asymmetric --mask --ab
# Optional cross-mode routed + shared quantization
bash scripts/run_fp8_se.sh test --quantization blockwise --shared-quantization ptpc --ab
```

The W8A8 runners default to the `glm5.3-flash` preset (`H=4096, I=2048, E=288, topk=8`) and test eager execution, CUDAGraph replay, alternating A/B inputs, prepacked inputs, and decode argument/overlap checks. Use `--sp-only` to verify against the independent Triton FP8 MMA reference (`FP8GroupedReference` + `FP8SharedReference`) when `deep_gemm.fp8_fp8_mega_moe` is unavailable.

### Reference checks

Both references weight the BF16 W2 returns in top-k order using FP32 fused multiply-add. In eager execution and graph replay, the suite checks each routed return, the optional shared expert output and the final output bit for bit against the independent quantized reference. It checks cumulative expert receive counts after every call.

By default, the suite also compares staged activations, input scales for both precisions, expert IDs and routing weights on active rows with MegaMoE and requires identical final BF16 outputs on every rank. MegaMoE stores masked routes with ID `-1` and weight `0`. For fused SE, the suite checks the MegaMoE routed output, the concurrent PTPC output and their BF16 sum against the independent reference. Use `test --sp-only` to skip the MegaMoE comparison.

In the JSON report, `sp_rank_passes` counts ranks that passed the SP MoE checks. The case verdict `passed` includes the MegaMoE checks when enabled. The report gives the largest absolute error and lowest cosine similarity across comparisons. Cosine similarity is diagnostic only.

### Readiness checks

Use `readiness --num-tokens T` to alternate two inputs at fixed addresses. The test checks the final output, routed returns and any shared expert output bit for bit against their references. Choose a `--clamp` that produces distinct, finite outputs on every rank. The optional `--seed` applies only to this test. Use `--mode eager` to run without graph capture.

Fixed-address tests for both precisions track the BF16 input, route IDs and routing weights alongside the workspace, weights and output. The W4A4 tests enable placement tracing to record the dispatch grid size even if `SP_MOE_VERIFY_MASK=0`. With or without SE, selected inputs alternate even routing and uneven per-expert row counts. These cases verify the stripe count plus one exit ticket per dispatch CTA, the W1 and W2 claim counters and the readiness credits for each tile. The checks cover M32 on EP8, M48 on EP8/16/32, M64 on EP64, M96 on EP16/32/64 and M192 on EP32/64. On ring reuse they verify row claims, cumulative pull and retirement counts and the alternating W1 masks. A null `credits_ok` means the input has no counter check. On EP64 with 128 tokens and one dispatch CE, M192 also covers both W2 split points and a 193-row expert. On EP32 with 256 tokens, the M192 cases alternate per-expert peaks of 64/65 and 128/129 on even ranks to check gate pairing and the second down-projection range.

Omit `--num-tokens` for variable-length inputs. With `--calls-per-case N`, the test checks the final output and cumulative receive counts after N consecutive calls. For N greater than one, graph mode writes earlier results to a separate buffer so a missing final write cannot reuse them. Use `--debug` for diagnostics in this mode.

## Benchmarks

The [benchmark driver](../benchmarks/common.py) measures graph replay at 1, 2, 4, 8, 16, 32, 64, 128 and 256 tokens per rank by default. Use `--num-tokens` to select token counts per rank, `--mode eager` to time eager calls or `--arm sp` to measure SP MoE alone. Workspace capacity defaults to the largest requested token count. Set `--num-max-tokens-per-rank` to keep capacity fixed across separate runs.

The [SP MoE workload](../tests/common.py) samples distinct experts for each token using a fixed seed per rank. Each token count uses a prefix of the same input and route tensors. Use `--skew` to route every token to the first top-k experts.

Both precisions default to `--include-pre-dispatch`, following the [MegaMoE complete-call benchmark](https://github.com/t-head/DeepGEMM-for-sail/blob/main/tests/bench_mega_moe.py). Each implementation starts with the same routed BF16 hidden states, top-k IDs and FP32 routing weights and ends at the final BF16 output. Input conversion, routing, communication, expert computation and combine are timed on every forward. Both sides reuse the same prequantized shared expert inputs when SE is enabled.

### W4A8

SP MoE quantizes the BF16 routed input to E4M3 during dispatch, with one FP32 scale per token. The baseline calls `mega_moe_pre_dispatch` before every MegaMoE decode, including graph replays.

```bash
bash scripts/run.sh bench --warmup 10 --iterations 100 --repeats 30
bash scripts/run_se.sh bench --warmup 10 --iterations 100 --repeats 30
```

### W4A4

SP MoE packs BF16 activations into MXFP4 during dispatch. MegaMoE calls `mega_moe_pre_dispatch` before each decode, including graph replays. This counts cross-rank work even on releases that publish routes and scales during input preparation.

```bash
bash scripts/run_fp4.sh bench --warmup 10 --iterations 100 --repeats 30
bash scripts/run_fp4_se.sh bench --warmup 10 --iterations 100 --repeats 30
```

### W8A8

SP MoE quantizes BF16 routed inputs to E4M3 during dispatch (per-token FP32 scales in PTPC mode, or 1×128 FP32 scales in blockwise mode) and fuses the matching PTPC or blockwise W8A8 shared expert. The default sweep covers `T = 1..1024` tokens per rank on `glm5.3-flash`.

```bash
bash scripts/run_fp8.sh bench --quantization ptpc --warmup 10 --iterations 100 --repeats 30
bash scripts/run_fp8_se.sh bench --quantization ptpc --warmup 10 --iterations 100 --repeats 30
bash scripts/run_fp8.sh bench --quantization blockwise --warmup 10 --iterations 100 --repeats 30
bash scripts/run_fp8_se.sh bench --quantization blockwise --warmup 10 --iterations 100 --repeats 30
```

### Decode-only measurements

Use `--decode-only` to stage routed inputs once outside timing and reuse them for every forward. W4A4 comparisons in this mode require DeepGEMM with [Stage 1 dispatch](https://github.com/t-head/DeepGEMM-for-sail/commit/04afb1180ca45770b0502fbdceca62acefef9883). Earlier releases require cross-rank publication on each call. With those releases, use the default complete-call comparison or `--decode-only --arm sp` to measure SP MoE alone.

### DSV4.1-Flash accuracy and decode performance

The W4A8 and W4A4 results cover EP8, EP16, EP32 and EP64. Each EP has nine decode points measured from BF16 input. The shared expert baseline runs PTPC in parallel with MegaMoE.

| Routed precision | Routed only | With shared expert |
| --- | --- | --- |
| W4A8 | [Report](sp_moe.md) · [Chart](dsv41_flash_sp_moe.png) | [Report](sp_moe_se.md) · [Chart](dsv41_flash_sp_moe_se.png) |
| W4A4 | [Report](fp4_sp_moe.md) · [Chart](dsv41_flash_fp4_sp_moe.png) | [Report](fp4_sp_moe_se.md) · [Chart](dsv41_flash_fp4_sp_moe_se.png) |
| W8A8 (GLM-5.3-Flash, PTPC / Blockwise) | [Report](fp8_sp_moe.md) · [PTPC](glm53_flash_fp8_ptpc_sp_moe.png) · [Blockwise](glm53_flash_fp8_bw_sp_moe.png) | [Report](fp8_sp_moe_se.md) · [PTPC](glm53_flash_fp8_ptpc_sp_moe_se.png) · [Blockwise](glm53_flash_fp8_bw_sp_moe_se.png) |

### Timing and speedup

In a single distributed run, the driver measures every requested token count for the baseline first, then repeats the same sequence for SP MoE. It keeps the BF16 baseline outputs for bitwise checks, including repeated token counts. The JSON field `measurement_order` identifies the two passes.

Each arm runs one setup forward and 10 warmup forwards by default. Graph mode primes the graph once. Before each batch the driver fills the output with NaNs and synchronizes the device before the Gloo barrier. Each batch times 100 complete forwards (`--iterations`) with one pair of device events. JIT compilation, weight transforms, Gloo barriers and bitwise output checks are outside the timed interval.

On multiple nodes, each graph replay starts with one extra untimed forward to absorb differences in launch time across ranks. Both SP MoE and MegaMoE record the start and end events inside the graph, around the remaining forwards. With the defaults, each replay executes 101 forwards and measures the last 100. Single-node graph replay and eager execution use no extra forward. The JSON field `untimed_forwards_per_batch` records this count.

The driver divides each batch duration by the number of timed forwards. Gloo takes the maximum across ranks for each batch using CPU tensors. The driver reports the median, minimum, maximum and samples in microseconds across 30 batches (`--repeats`). Each batch's final output must match the setup output bit for bit. When both arms run, their BF16 results must also match on every rank.

The routed baseline runs MegaMoE. For fused SE, the baseline launches MegaMoE on the calling stream and W8A8 PTPC on a separate stream. The streams fork before the timed routed step, including pre-dispatch when enabled. A [Sail Triton kernel](../tests/common.py) fuses SwiGLU and FP8 quantization between the projections. The calling stream waits for PTPC and adds the two BF16 outputs before timing ends. Both accuracy and benchmark reports mark this baseline with `baseline_shared_execution: parallel_streams`.

Each point's speedup is the baseline median latency divided by the SP MoE median latency. The report field `comparison.mean_of_pointwise_speedups` gives each token count equal weight. The field `comparison.speedup_from_mean_latency` divides the mean baseline latency by the mean SP MoE latency.

## Test and benchmark configuration

Launch one process per PPU. Select the group size with `SP_MOE_NUM_NODES` and `SP_MOE_NPROC_PER_NODE`. The W4A8 runners accept 8, 16, 32 or 64 ranks. For multi-node runs, all ranks need directly mapped ICN peer memory. Run the same command on each node with the same rendezvous address and port and a distinct zero-based node rank.

All runners accept `--clamp` from zero through the largest finite FP32 value (default 10). Fixed-address readiness requires a value that remains positive after FP32 conversion. Use `--output-json PATH` to write results from rank zero.

| Environment variable | Default | Effect |
| --- | --- | --- |
| `SP_MOE_NPROC_PER_NODE` | `8` | Processes per node |
| `SP_MOE_NUM_NODES` | `1` | Number of nodes |
| `SP_MOE_NODE_RANK` | Required for multiple nodes | Unique zero-based node index across the job |
| `MASTER_ADDR` | Required for multiple nodes | Address of node zero |
| `MASTER_PORT` | `29500` | Multi-node rendezvous port |
| `SP_MOE_PYTHON_BIN` | `python` | Python interpreter |
