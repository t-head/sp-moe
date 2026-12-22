# SP MoE Accuracy and Performance

[Accuracy tests](#accuracy-tests) · [Benchmarks](#benchmarks) · [Test and benchmark configuration](#test-and-benchmark-configuration)

Follow the [installation guide](../README.md#installation) and run the commands below from the repository root. The [DSV4.1-Flash preset](../tests/common.py) defines the MoE layer dimensions, the default routed expert count and top-k. The tests and benchmarks generate synthetic activations, expert weights and routing data without loading a model checkpoint.

The test suite uses [DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) for the quantized reference and MegaMoE baseline. The serial shared expert baseline also uses Sail Triton. Both packages are pinned in [requirements.txt](../requirements.txt) and are optional for inference.

## Accuracy tests

Run `test` for the full suite or select `--case-category default`, `boundary` or `asymmetric`. The asymmetric suite pairs 0, 1 and 16 local tokens on rank 0 with 192 or 256 tokens on each other rank. For both precisions with and without SE, it also checks 1 versus 248, 255 and 256 tokens in both directions and alternates 192 and 256 tokens across ranks. An explicit `--capacity` filters built-in cases by their largest per-rank token count. Explicit token counts must fit the requested capacity.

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
bash scripts/run_fp4.sh readiness --num-tokens 192 --steps 200
bash scripts/run_fp4_se.sh test
bash scripts/run_fp4_se.sh test --case-category asymmetric
bash scripts/run_fp4_se.sh readiness --num-tokens 192 --mode graph --steps 200  # EP8
bash scripts/run_fp4_se.sh readiness --num-tokens 128 --mode graph --steps 200  # EP16
```

The [W4A4 input quantizer](../tests/fp4_sp_moe_cases.py) uses the same BF16 `amax / 6` rule as MegaMoE for each group of 32 values. W4A4 requantizes the FP32 SwiGLU result to MXFP4 using the smallest power of two covering `max(amax, 1e-10) / 6`. The W4A4 boundary suite checks the M128 split with fixed per-expert row counts. On compact shared-expert runs it also reuses a workspace across the first three M128/M192 transitions, including ranks on opposite sides of each threshold.

On EP8 and EP16 the W4A4 shared-expert boundary suite also tests 14 routed experts per rank (112 and 224 total). With one dispatch CE, this configuration exercises the M192 and M256 shared tiles, the transition to three M128 shared tiles, and asymmetric inputs in both directions. The hidden dimensions and top-k stay fixed. The JSON field `num_experts` identifies the total routed expert count. The default boundary suite allocates separate workspaces for larger cases. An explicit `--capacity` skips cases above the limit.

### Reference checks

Both references weight the BF16 W2 returns in top-k order using FP32 fused multiply-add. In eager execution and graph replay, the suite checks each routed return, the optional shared expert output and the final output bit for bit against the independent quantized reference. It checks cumulative expert receive counts after every call.

By default, the suite also compares staged activations, scales, expert IDs and routing weights on active rows with MegaMoE and requires identical final BF16 outputs on every rank. MegaMoE stores masked routes with ID `-1` and weight `0`. For fused SE, the suite checks the MegaMoE routed output, the serial PTPC output and their BF16 sum against the independent reference. Use `test --sp-only` to skip the MegaMoE comparison.

In the JSON report, `sp_rank_passes` counts ranks that passed the SP MoE checks. The case verdict `passed` includes the MegaMoE checks when enabled. The report gives the largest absolute error and lowest cosine similarity across comparisons. Cosine similarity is diagnostic only.

### Readiness checks

Use `readiness --num-tokens T` to alternate two inputs at fixed addresses. The test checks the final output, routed returns and any shared expert output bit for bit against their references. Choose a `--clamp` that produces distinct, finite outputs on every rank. The optional `--seed` applies only to this test. Use `--mode eager` to run without graph capture.

Fixed-address W4A4 tests enable placement tracing to record the dispatch grid size, even if `SP_MOE_VERIFY_MASK=0`. With SE, the tests at 192 and 256 tokens on EP8 or 96 and 128 on EP16 also alternate balanced routing with 15/16/17, 31/32/33 and 47/48/49 rows per expert. They check that the M48 ticket count equals the number of stripes plus one exit ticket per launched dispatch CTA, and that every tile has exactly 48 readiness credits.

Omit `--num-tokens` for variable-length inputs. With `--calls-per-case N`, the test checks the final output and cumulative receive counts after N consecutive calls. For N greater than one, graph mode writes earlier results to a separate buffer so a missing final write cannot reuse them. Use `--debug` for diagnostics in this mode.

## Benchmarks

The [benchmark driver](../benchmarks/common.py) measures graph replay with staged inputs at 1, 2, 4, 8, 16, 32, 64, 128, 192 and 256 tokens per rank by default. Use `--tokens` to select token counts per rank, `--mode eager` to time eager calls or `--arm sp` to measure SP MoE alone.

### W4A8

```bash
bash scripts/run.sh bench --warmup 10 --iters 100 --repeats 30
bash scripts/run_se.sh bench --warmup 10 --iters 100 --repeats 30
```

For W4A8, `--include-pre-dispatch` adds routed input quantization and staging to both the SP MoE and MegaMoE timings. Shared expert inputs remain staged.

### W4A4

```bash
bash scripts/run_fp4.sh bench --warmup 10 --iters 100 --repeats 30
bash scripts/run_fp4_se.sh bench --warmup 10 --iters 100 --repeats 30
```

### DSV4.1-Flash accuracy and decode performance on EP8 and EP16

| Routed precision | Routed only | With shared expert |
| --- | --- | --- |
| W4A8 | [Report](sp_moe.md) · [Chart](dsv41_flash_sp_moe.png) | [Report](sp_moe_se.md) · [Chart](dsv41_flash_sp_moe_se.png) |
| W4A4 | [Report](fp4_sp_moe.md) · [Chart](dsv41_flash_fp4_sp_moe.png) | [Report](fp4_sp_moe_se.md) · [Chart](dsv41_flash_fp4_sp_moe_se.png) |

### Timing and speedup

For each token count and implementation, the commands run 10 untimed warmup steps (`--warmup`) and measure 30 batches (`--repeats`) of 100 decode steps each (`--iters`). The driver divides each batch time by the number of steps, takes the slowest rank for that batch and reports the median across batches.

The routed baseline runs MegaMoE. For fused SE, the baseline runs MegaMoE followed by two serial W8A8 PTPC projections. A [Sail Triton kernel](../tests/common.py) fuses SwiGLU and FP8 quantization between the projections. The timed step includes the final BF16 addition.

Each point's speedup is the baseline median latency divided by the SP MoE median latency. The report field `comparison.mean_of_pointwise_speedups` gives each token count equal weight. The field `comparison.speedup_from_mean_latency` divides the mean baseline latency by the mean SP MoE latency.

## Test and benchmark configuration

Launch one process per PPU. Select the group size with `SP_MOE_NUM_NODES` and `SP_MOE_NPROC_PER_NODE`. The W4A8 runners accept 8 or 16 ranks. For multi-node runs, all ranks need directly mapped ICN peer memory. Run the same command on each node with the same rendezvous address and port and a distinct zero-based node rank.

All runners accept `--clamp` from zero through the largest finite FP32 value (default 10). Fixed-address readiness requires a value that remains positive after FP32 conversion. Use `--output-json PATH` to write results from rank zero.

| Environment variable | Default | Effect |
| --- | --- | --- |
| `SP_MOE_NPROC_PER_NODE` | `8` | Processes per node |
| `SP_MOE_NUM_NODES` | `1` | Number of nodes |
| `SP_MOE_NODE_RANK` | Required for multiple nodes | Unique zero-based node index across the job |
| `MASTER_ADDR` | Required for multiple nodes | Address of node zero |
| `MASTER_PORT` | `29500` | Multi-node rendezvous port |
| `SP_MOE_PYTHON_BIN` | `python` | Python interpreter |
