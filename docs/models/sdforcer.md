# SDForcer

Family: `sdforcer`. ComfyUI loads SDForcer with its `Trellis2` class
(`comfy/ldm/trellis2`), which switches on an `ml_adapter` and wider inputs when the
file has them. The family name and the `SDForcer` alias exist only in this
converter, so `--architecture SDForcer` works; `Trellis2` still names the
`trellis2` family used for TRELLIS.2 and Pixal3D.

## Detection

ComfyUI treats a file as SDForcer when `img2shape` or `shape2txt` has
`ml_adapter.weight`, and then assumes the widths below. The converter checks them
before it selects the family:

| Tensor | Requirement |
| --- | --- |
| `ml_adapter.weight` of the three sparse models | 3088 inputs, as many outputs as the image context is wide |
| `img2shape_512` `proj_linear` | two more inputs (visibility) than the other sparse models |
| `shape2txt.input_layer.weight` | 98 inputs: two 32-channel latents and the 34-channel texture guide |
| Every model | matching `to_qkv`, `to_kv`, `proj_linear` and timestep embedder widths |

A file with the adapter and a missing or different tensor is refused instead of
being converted as plain Trellis2. A file may hold all four models, only the
texture model, or only the shape and structure models, as in ComfyUI.

## Recipe

```sh
comfyquant sdforcer_bf16.safetensors --no-config --format int8-convrot \
  --device cuda --target-runtime nvidia --max-memory 1G \
  --output sdforcer_int8_convrot.safetensors --validate
```

It selects the same 930 linears as the official
[`sdforcer_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/SDForcer/blob/main/diffusion_models/sdforcer_int8_convrot.safetensors),
with 256-wide groups:

| Part | Linears in each of the 30 blocks |
| --- | --- |
| All four models | `self_attn.to_qkv/to_out`, `cross_attn.cross_attn_block.to_q/to_kv/to_out`, `mlp.mlp.0/2` |
| `img2shape`, `shape2txt`, `structure_model` | `cross_attn.proj_linear` |

The `proj_linear` layers of `img2shape_512` stay at source precision, as in the
official file: 2050 inputs do not divide into ConvRot groups. The adapters, input
and output layers, timestep embedders, shared and per-block modulation and all norms
also stay. Other formats use the same layer set; there is no official lower-bit
file to compare them with.

The `trellis2` policy is unchanged and still keeps every `proj_linear`, so it
would select 840 linears here.

The shape and texture VAEs, the DINOv3 encoder and the Qwen-Image files in the same
repository are separate checkpoints and are not covered here.

## Evidence

Read on 2026-12-24 from the Hub's header view of the official INT8 and BF16 files at
commit `0b6bd47c`, against ComfyUI `d51e0b50` (SDForcer support: `25c0ed28`). The view
expands block 0 of `shape2txt` and `structure_model`. The other blocks and the two
`img2shape` models follow from the file sizes: ComfyUI's tensor list reproduces
the BF16 size exactly, and 930 INT8 layers reproduce the INT8 size to within 16
bytes, while also quantizing the 2050-wide projections would make it 94 MB smaller.

Synthetic tests build ComfyUI's full model on the meta device and compare its names,
shapes and selection with the official layer set. They also convert a small one-block
model to INT8 ConvRot and W4A8, load it strictly and compare the structure, 512
shape, shape and texture forwards with the unquantized model, including the adapter.

No SDForcer checkpoint was converted or run. Mesh and texture quality, speed and
memory are not established.
