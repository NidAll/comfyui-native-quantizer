---
name: comfyquant
description: Quantize a diffusion model, audio model or text encoder for ComfyUI with the comfyquant CLI, and choose the format for the user's GPU. Use when someone wants a ComfyUI safetensors model to be smaller or fit their VRAM, asks which of INT8, W6A8, W5A8, W4A8, FP8 or NVFP4 suits their hardware, or needs to verify a converted checkpoint. Not for GGUF, or for adding a new architecture to the quantizer.
---

# Quantize a model with comfyquant

Goal: one verified checkpoint in a format that suits the GPU that will run it, with
an honest account of what was tested.

The installed tool decides what exists. Read `comfyquant --help` and `--list-formats`
before using an option from memory. Format advice is in `docs/choosing-a-format.md`
in the repository, or
<https://github.com/NidAll/comfyui-native-quantizer/blob/main/docs/choosing-a-format.md>.
Read it before recommending anything.

## Limits

- Ask before installing a package or downloading a model; give the name and size.
- Keep the source file. Use `--overwrite` only if the user asks for it.
- Pickle files (`.ckpt`, `.pt`, `.bin`) can run code. Use `--trust-pickle` only after
  the user confirms that they trust the source.
- Publishing the result is a separate request. Check the model licence first, and add
  `--strip-gpu-identity` when converting for publication.

## 1. Look at the machine

```sh
comfyquant --version
comfyquant --no-config --diagnose
```

If the command is missing, find the Python environment that runs ComfyUI and offer to
install the tool there, following the README. Also check the GPU name and VRAM, system
RAM and free disk space.

`format_warnings` describes **this** GPU. If the model will run elsewhere, ask which GPU
that is and use the table in the format guide instead.

## 2. Ask only what you cannot find out

At most three questions: which model file, what matters most (quality, size or speed),
and whether it will run on this machine.

Then check whether an official quantized version exists. If it does, offer it first.

## 3. Inspect the file

```sh
comfyquant --no-config MODEL.safetensors --inspect
```

- **Already quantized:** stop and look for the BF16 or FP16 original.
- **Unknown or ambiguous architecture:** stop. Do not force `--architecture` to get past
  it. Point the user to `docs/models/` or to opening an issue.
- **Known model:** read its guide in `docs/models/` if there is one (on GitHub when only the
  package is installed). Some need extra options, such as `--components all` for checkpoints
  that bundle text encoders.

## 4. Recommend one format and one fallback

Give the reason in a sentence and label the evidence exactly as the guide does: run on
real models, synthetic only, or from code. Do not promise a speed, a VRAM figure or a
quality level. If the choice is unclear, use `int8-convrot`. Offer `w3a8` only when the
user asks for the smallest file, and call it experimental.

## 5. Dry run

```sh
comfyquant --no-config MODEL.safetensors --format int8-convrot \
  --output OUTPUT.safetensors --dry-run > dry-run.log 2>&1
```

The log has one line per tensor. Read the `candidate layers` or `quantized layers` line first,
then search for a tensor only when the count looks wrong.

Compare the number of selected layers with the model's guide when it gives one. Very few
selected layers means little will be saved: find out why before continuing. `w3a8` to
`w6a8` print the expected output size; for other formats, estimate it from the size table in
the format guide. A `mixed` dry run analyses the weights, so it can
take minutes on a large model.

Confirm the plan with the user: format, output path, expected size and free disk space.

## 6. Convert and verify

```sh
comfyquant --no-config MODEL.safetensors --format int8-convrot \
  --max-memory 512M --output OUTPUT.safetensors --validate
comfyquant --no-config --verify-output OUTPUT.safetensors
```

On failure, read the message and change one thing:

| Problem | Try |
| --- | --- |
| GPU out of memory | The smaller `--max-memory` named in the message, then `--device cpu`. For `w3a8` to `w6a8` and `mixed`, add `--resume --allow-budget-change` to keep finished layers |
| Not enough disk space | Another drive for `--output`; `--dry-run` prints the space needed |
| Interrupted `w3a8` to `w6a8` or `mixed` run | The same command with `--resume` |
| Error gate refused the file | A less aggressive format or `--optimizer mse`; do not just raise the gate |

## 7. Test in ComfyUI

Load the file in the user's normal workflow and compare it with the original using the
same seed, prompt, size and steps. Look at the outputs before describing them. If the
original does not fit on the GPU, say that no direct comparison was possible.

The workflow may need files that are missing, such as a text or image encoder. Ask before
downloading them. A test that leaves one out is still useful, but say which part of the model
it did not cover.

## 8. Report

State the file, format, layer count, size before and after, and the result of each check.
Separate what was verified (file integrity, weight error) from what was seen in ComfyUI,
and name anything not tested. Valid weights alone are not evidence of good images, audio
or speed.
