# Choosing a format

Start with the GPU that will **run** the model. The machine that converts it can
be different: conversion streams the file, works on CPU, and can target another
runtime with `--target-runtime`.

**Short answer:** use `int8-convrot`. Go to `w6a8`, `w5a8` or `w4a8`, in that order,
only when INT8 does not fit, and keep the INT8 or BF16 file to compare against.

Before converting, look for an official quantized file for your model, for
example on [Comfy-Org](https://huggingface.co/Comfy-Org). Downloading it is often
easier, and its layer choice can be reproduced with an
[exact recipe](models/comfy-org-recipes.md).

## By GPU

Run `comfyquant --no-config --diagnose`. `format_warnings` names the formats your
NVIDIA GPU cannot accelerate.

| Inference GPU | First choice | If it must be smaller | Avoid | Evidence |
| --- | --- | --- | --- | --- |
| NVIDIA RTX 20, GTX 16, T4 (SM 7.5) | `int8-convrot` | `w6a8`, `w5a8`, then `w4a8`, with comfy-kitchen 0.2.43+ | `fp8-*`, `nvfp4`, `mxfp8` | INT8 run on real models; rest from code |
| NVIDIA RTX 30 (SM 8.6) | `int8-convrot` | `w6a8`, `w5a8`, then `w4a8` | `fp8-*`, `nvfp4`, `mxfp8` | INT8 and W4A8 run on real models; W6A8 and W5A8 synthetic |
| NVIDIA RTX 40 (SM 8.9) | `int8-convrot` | `w6a8`, `w5a8`, then `w4a8` | `nvfp4`, `mxfp8` | From code |
| NVIDIA RTX 50 (SM 12.0) | `int8-convrot` | `w6a8`, `w5a8`, `w4a8` or `nvfp4` | `int4-convrot` for speed: it runs as INT8 | From code |
| AMD RDNA3, RDNA4 | `int8-convrot` | `w4a8` | `nvfp4`, `mxfp8` | From code |
| AMD RDNA2 and older | Test `int8-convrot` against BF16 | | Expecting a speedup: no matrix cores | From code |
| Intel, Apple, CPU | BF16 or FP16 | `int8-convrot` for storage | Expecting a speedup: ComfyUI emulates INT8 | From code |

"From code" means the installed ComfyUI and Kitchen sources (reviewed 2026-12-12,
Kitchen 0.2.43) enable or refuse that path. Nobody has reported a run to this
project yet. A format that is not accelerated usually still loads, but ComfyUI
dequantizes it, which can be slower than BF16.

On RTX 20, GTX 16 and T4, comfy-kitchen older than 0.2.43 runs `w6a8`, `w5a8`,
`w4a8` and `w3a8` on a slow path. Update it before choosing one of them.

On NVIDIA, ComfyUI also needs a PyTorch build for CUDA 13.0 or newer. With an
older build it disables the optimized kernels and prints a warning at startup.

## By size

Approximate size of the **quantized layers** compared with BF16. Protected layers
keep their precision, so the whole file shrinks less.

| Format | Share of BF16 | Weight error | Notes |
| --- | --- | --- | --- |
| `mxfp8` | 52% | | Accelerated from SM 10.0 |
| `int8`, `int8-convrot` | 50% | 0.8% | Lowest risk. ConvRot spreads outliers before rounding |
| `fp8-e4m3`, `fp8-e5m2` | 50% | | Accelerated from SM 8.9 |
| `w6a8` | 41% | 2.1% | Needs comfy-kitchen 0.2.36+ and ComfyUI 0.38.0+ |
| `w5a8` | 35% | 4.0% | Needs comfy-kitchen 0.2.42+ and ComfyUI 0.47.0+ |
| `w4a8` | 28% | 7.3% | Results vary by model |
| `nvfp4` | 28% | | Accelerated from SM 10.0 |
| `int4-convrot` | 25% | | 4-bit activations too: highest risk |
| `w3a8` | 22% | 15% | Experimental. Same versions as `w5a8` |

Weight error is the average relative error of the rotated formats on 114 layers from
two small models (INT8 measured with ConvRot). It ranks the formats; it does not
predict how images or audio will look or sound. `w3a8` to `w6a8` all run on the same
INT8 arithmetic, so choosing fewer bits saves memory, not time.

`mixed` chooses a format per layer. It is worth the effort when you can provide
[calibration data and measured costs](adaptive-mixed.md).

## Will it fit?

A smaller file does not need proportionally less VRAM. Resolution, batch size,
the text encoder, the VAE and LoRAs all add to it, and ComfyUI can offload part
of a model to system RAM at some cost in speed. Treat file size as a rough lower
bound for keeping that model fully on the GPU, then measure your own workflow.

For the conversion itself:

- **Disk:** `int8`, `int4`, `fp8`, `nvfp4` and `mxfp8` need about the size of the
  output, `w3a8` to `w6a8` and `mixed` twice that. `--dry-run` prints the amount, and
  a conversion stops at the start if it is missing.
- **Working memory:** `--max-memory 512M` is a good start on a small GPU. It limits
  temporary work, not total process memory. `nvfp4` and `mxfp8` need enough for
  their largest layer.
- **No usable GPU:** add `--device cpu`. It is slower and needs no VRAM.

## Check the result

1. `--validate` and `--verify-output` prove the file is intact and close to the
   source weights. They do not prove that images or audio look and sound right.
2. Run the same workflow, seed and settings with the original and the quantized
   file. Small layout changes are normal; lost detail, banding or broken text are not.
3. If quality drops, step back up: `w3a8` → `w4a8` → `w5a8` → `w6a8` →
   `int8-convrot`, or try `--optimizer mse`, which searches better scales and takes longer.

When you report a result, include the model, format, GPU family, PyTorch, Kitchen
and ComfyUI versions, and whether you compared it with the original.
