# ACE Music V1 Flash

Family: `ace_music_flash` (ComfyUI class `AceMusicFlash`,
`comfy/ldm/ace/music_flash.py`). The ComfyUI checkpoint is one file holding a
Qwen3.5-hybrid DiT, a looped language model, two text encoders and the audio
decoder. It is unrelated to `ace_step`.

## Recipe

```sh
comfyquant ace_music_v1_flash_bf16.safetensors --no-config --format int8-convrot \
  --components all --device cuda --target-runtime nvidia --max-memory 1G \
  --output ace_music_v1_flash_int8_convrot.safetensors --validate
```

`--components all` matters: it selects the same 600 linears as the
[official INT8 ConvRot file](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash),
150 in each of the DiT, `lm`, `lyrics_encoder` and `prompt_encoder` stacks, with
256-wide groups. Without it only the DiT is quantized.

| Precision | Tensors |
| --- | --- |
| Quantized | `self_attn.q/k/v/o_proj`, `linear_attn.in_proj_qkv/in_proj_z/out_proj`, `mlp.gate/up/down_proj` |
| Source | `in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`, refiner banks and scales, norms, token/time/position embeddings, the LM loop projection, DiT boundary projections, tokenizers and the audio decoder |

The same selection applies to W4A8, W6A8 and mixed output; there is no official
file for those formats. [Exact-recipe extraction](comfy-org-recipes.md) works too:

```sh
python scripts/read_comfy_org_recipe.py Comfy-Org/ACE-Music-V1-Flash \
  checkpoints/ace_music_v1_flash_int8_convrot.safetensors --output ace-flash-recipe.json
```

## Input layout

Use a floating-point repack with ComfyUI names (`model.diffusion_model.`,
`text_encoders.`, `vae.`). The original
[ACE-Music repository](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) splits
the model into differently named files, stores `proj_in`/`proj_out` as
convolutions, and is not accepted directly. Its `lm-int8` and `lm-int4` folders
use grouped `compressed-tensors` weights for another runtime, so they are not the
reference here.

## Evidence

Read from headers on 2026-12-12: the official INT8 file at `2af5ac78` and a
community BF16 repack with identical weight names and shapes. Synthetic tests
check the full DiT selection on the installed ComfyUI model, convert a reduced
bundle with all four stacks, and load linear-attention, full-attention and refiner
blocks strictly for a forward comparison. No real checkpoint was converted; audio
quality and speed are not established.
