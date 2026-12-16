# SenseNova U1

Family: `sensenova_u15` (ComfyUI class `SenseNovaU15`, `comfy/ldm/sensenova`). It
covers the single-file SenseNova U1.6 8B MoT checkpoint: one language backbone
with separate understanding and generation (`_mot_gen`) weights, a vision tower
and the `fm_modules` flow head. Detection needs the generation patch embedding and
the first `q_proj_mot_gen`, so plain Qwen-style text encoders are not claimed.

## Recipe

```sh
comfyquant sensenova_u1.6_8b_mot_bf16.safetensors --no-config --format int8-convrot \
  --device cuda --target-runtime nvidia --max-memory 1G \
  --output sensenova_u1.6_8b_mot_int8_convrot.safetensors --validate
```

INT8 and INT8 ConvRot select the same 590 weights, with 256-wide groups, as the
official file `checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors` in
[Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1):

| Part | Weights |
| --- | --- |
| 42 layers, understanding | `self_attn.q/k/v/o_proj`, `mlp.gate/up/down_proj` |
| 42 layers, generation | `self_attn.q/k/v/o_proj_mot_gen`, `mlp_mot_gen.gate/up/down_proj` |
| Vocabulary | `language_model.model.embed_tokens`, `language_model.lm_head` |

All norms, the vision tower and `fm_modules` keep source precision, as in the
official file. There is no official lower-bit file, so W4A8, W6A8, mixed and the
other formats leave the token embedding and output head at source precision and
select the remaining 588 linears.

ComfyUI renames SenseNova keys (`text_encoders.` for the understanding side,
`model.diffusion_model.` for the generation side) before it reads quantization
metadata. Layer configurations are therefore written inline as `.comfy_quant`
tensors, which travel with each weight, as the official file does.

## Per-layer settings

The policy writes one setting for every layer. The official header suggests one
exception: block 0 `mlp.down_proj` carries a 108-byte config where its neighbours
carry 72 bytes, consistent with an extra `"full_precision_matrix_mult": true`.
Only block 0 was visible. To reproduce the official per-layer settings exactly,
extract a recipe and pass it with `--reference-recipe` (see
[Comfy-Org recipes](comfy-org-recipes.md)):

```sh
python scripts/read_comfy_org_recipe.py Comfy-Org/SenseNova-U1 \
  checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors --output sensenova-recipe.json
```

## Evidence

The official INT8 header was read on 2026-12-16 from the repository's main
branch, without pinning a revision; the selection was compared with ComfyUI
`d01a9478`. The file-size difference between the official BF16 and INT8 files fits
590 INT8 weights with per-row scales and nothing else. Synthetic CPU tests check
the full 42-layer selection, convert a small model to INT8 ConvRot and W4A8, and
reproduce a per-layer setting through a reference recipe.

Not established: loading a converted file in ComfyUI, GPU conversion, real
checkpoint conversion, image quality and speed.
