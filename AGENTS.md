# Working on the quantizer

For coding agents and their users. Read [architecture](docs/architecture.md) for module
ownership and [contributing](CONTRIBUTING.md) for setup and checks.
To convert a model rather than change this code, use `skills/comfyquant/SKILL.md`.

If `AGENTS.local.md` exists, read it too. It holds one checkout's private settings: @AGENTS.local.md

## Scope

- This repository ships a CLI and a Python library. Do not add a TUI or GUI, or their dependencies.
- Keep adapters thin and library imports independent of the CLI. New Python callers use
  `native_quantizer.api` and `ConversionOptions`.
- Implementation lives in `native_quantizer/`. The root Python files are compatibility entry points.

## Contracts to preserve

- Source files, quality gates, format metadata, bounded work, resume identity and atomic publication.
- W3A8 to W6A8 and mixed conversions resume; other formats restart atomically. Leave rejected resume
  journals unchanged.
- `--optimizer none` stays the default, and the original encoding stays a candidate under MSE.
  See [MSE optimization](docs/mse-optimization.md).
- NVFP4 and MXFP8 encoding on CUDA uses Kitchen's FP32 eager operations, not half-precision rounding.
- An explicitly requested backend that is unavailable must fail clearly. `auto` may choose CPU.
- Never pad or change checkpoint dimensions. Unsupported shapes keep source precision, including the
  6,826-wide Iris MLPs, even with explicit includes or mixed planning.
- A performance change needs an output-equivalence check and a bounded measurement. Do not remove
  validation to gain speed.

## Adding an architecture

Use `skills/comfyui-quantizer-architecture/SKILL.md`. Check tensor names, shapes, variants and the native
loader first. Keep input and output projections, embeddings, norms, modulation, routers and auxiliary
components at source precision unless model-specific evidence justifies otherwise. A policy does not
add a ComfyUI loader.

## Checks

```sh
python -m native_quantizer --no-config --self-test
python scripts/check.py
python scripts/check.py --comfy-root /path/to/ComfyUI --cuda
```

- Do not download model weights for development, tests or benchmarks. Use source, headers and small
  synthetic checkpoints.
- When conversion behavior changes, also run a small synthetic conversion with `--validate`.
- For optimizer changes, run `tests.cpu.test_mse_optimization` and `tests.cuda.test_mse_cuda`.
- Requested consumer or CUDA checks must fail, not skip, when a prerequisite is missing.

## Claims and publishing

- Report only checks that ran. Synthetic tests do not establish image or audio quality, full-model
  speed, VRAM or LoRA behavior. Update [support](docs/support.md) when the evidence changes.
- Keep credentials, personal paths, machine identity, weights and private media out of commits and reports.
- Commit, push, tag or release only when asked. Never reuse a published version or tag. See
  [releasing](docs/releasing.md).

## Read by task

| Work | Guide |
| --- | --- |
| Format advice for users | [Choosing a format](docs/choosing-a-format.md) |
| Support and quality claims | [Support](docs/support.md), [validation](docs/release-validation.md) |
| Mixed precision and calibration | [Adaptive mixed](docs/adaptive-mixed.md), [Kitchen pipeline](docs/kitchen-pipeline.md) |
| Three, five and six-bit formats | [W6A8, W5A8, W3A8](docs/w6a8.md) |
| Official layer recipes | [Comfy-Org recipes](docs/models/comfy-org-recipes.md) |
| One model family | Matching file in `docs/models/` |
