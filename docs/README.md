# SP MoE Accuracy and Performance

[Accuracy tests](#accuracy-tests) · [Benchmarks](#benchmarks) · [Test and benchmark configuration](#test-and-benchmark-configuration)

Follow the [installation guide](../README.md#installation) and run the commands below from the repository root. The [DSV4.1-Flash preset](../tests/common.py) defines the MoE layer dimensions, routed expert count and top-k. The tests and benchmarks generate synthetic activations, expert weights and routing data without loading a model checkpoint.

The test suite uses [DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) for the quantized reference and MegaMoE baseline. The serial shared expert baseline also uses Sail Triton. Both packages are pinned in [requirements.txt](../requirements.txt) and are optional for inference.

## Accuracy tests

Run `test` for the full suite or select `--case-category default`, `boundary` or `asymmetric`. Both precisions cover compact and full weight packets for W1 and W2, including mixed formats. The `run_se.sh` and `run_fp4_se.sh` runners add a fused W8A8 shared expert (SE) with per-token activation scales and per-channel weight scales (PTPC).

### W4A8

```bash
bash scripts/run.sh test --case-category default
bash scripts/run.sh test
bash scripts/run_se.sh test
bash scripts/run_se.sh readiness --num-tokens 192 --steps 200
```

The [W4A8 reference](../tests/sp_moe_cases.py) uses E4M3 × E5M2 with FP32 accumulation for W1. It rounds the SwiGLU result to BF16 before per-token FP8 quantization. The boundary cases cover tile transitions and repeat all four combinations of weight formats at the first token counts that select M96 and M192. Larger cases use a separate workspace and respect an explicit capacity limit.

### W4A4

```bash
bash scripts/run_fp4.sh test
bash scripts/run_fp4.sh readiness --num-tokens 192 --steps 200
bash scripts/run_fp4_se.sh test
bash scripts/run_fp4_se.sh test --case-category asymmetric
bash scripts/run_fp4_se.sh readiness --num-tokens 192 --mode eager --steps 200
```

The [W4A4 input quantizer](../tests/fp4_sp_moe_cases.py) uses the same BF16 `amax / 6` rule as MegaMoE for each group of 32 values. W4A4 requantizes the FP32 SwiGLU result to MXFP4 using the smallest power of two covering `max(amax, 1e-10) / 6`.

### Reference checks

Both references weight the BF16 W2 returns in top-k order using FP32 fused multiply-add. In eager execution and graph replay, the suite checks each routed return, the optional shared expert output and the final output bit for bit against the independent quantized reference. It checks cumulative expert receive counts after every call.

By default, the suite also compares staged activations, scales, expert IDs and routing weights on active rows with MegaMoE and requires identical final BF16 outputs on every rank. MegaMoE stores masked routes with ID `-1` and weight `0`. For fused SE, the suite checks the MegaMoE routed output, the serial PTPC output and their BF16 sum against the independent reference. Use `test --sp-only` to skip the MegaMoE comparison.

In the JSON report, `sp_rank_passes` counts ranks that passed the SP MoE checks. The case verdict `passed` includes the MegaMoE checks when enabled. The report gives the largest absolute error and lowest cosine similarity across comparisons. Cosine similarity is diagnostic only.

### Readiness checks

Use `readiness --num-tokens T` to alternate two inputs at fixed addresses. The test checks the final output, routed returns and any shared expert output bit for bit against their references. Choose a `--clamp` that produces distinct, finite outputs on every rank. The optional `--seed` applies only to this test. Use `--mode eager` to run without graph capture.

Omit `--num-tokens` for variable-length inputs. With `--calls-per-case N`, the test checks the final output and cumulative receive counts after N consecutive calls. For N greater than one, graph mode writes earlier results to a separate buffer so a missing final write cannot reuse them. Use `--debug` for diagnostics in this mode.

## Benchmarks

The [benchmark driver](../benchmarks/common.py) measures graph replay with staged inputs at 1, 2, 4, 8, 16, 32, 64, 128 and 192 tokens per rank by default. Use `--tokens` to select token counts per rank, `--mode eager` to time eager calls or `--arm sp` to measure SP MoE alone.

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
