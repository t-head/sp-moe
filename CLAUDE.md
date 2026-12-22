# SP MoE

## Git workflow

- Push changes only to feature branches. Merge changes into `main` through a pull request.

## Build

- Activate the Sail SDK environment. See [requirements.txt](requirements.txt) for tested versions.
- Run `bash build.sh` from the repository root. The wheel includes the PPU kernel sources for JIT compilation.

## Code organization

- Give each new operator API its own implementation and tests. Share only low-level instruction primitives across operators.
- Keep SP MoE tests in `tests/` and benchmarks in `benchmarks/`.

## Validation

- Run the relevant suite on Sail PPUs from `scripts/`. Use `run.sh` and `run_se.sh` for W4A8, or `run_fp4.sh` and `run_fp4_se.sh` for W4A4.
- See the [accuracy and performance guide](docs/README.md) for commands and benchmark settings.
