# Ideogram 4 and 4.6

Family: `ideogram4` (ComfyUI classes `Ideogram4` and `Ideogram46`,
`comfy/ldm/ideogram4`). Both versions share every block; 4.6 adds
`ref_latent_proj` and `reference_latent_indicator` for reference images. The
detector reports the version and refuses a file whose reference tensors are
missing or disagree with the model width.

## Recipe

```sh
comfyquant ideogram_4.6_bf16.safetensors --no-config --format int8-convrot \
  --device cuda --target-runtime nvidia --max-memory 1G \
  --output ideogram_4.6_int8_convrot.safetensors --validate
```

This selects the same 204 linears as the official INT8 ConvRot files for
[4](https://huggingface.co/Comfy-Org/Ideogram-4) and
[4.6 Dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), with
256-wide groups: in each of the 34 blocks, `attention.qkv`, `attention.o`,
`feed_forward.w1/w2/w3` and `adaln_modulation`. Text, time, latent and reference
projections, indicators, norms and the final layer keep source precision.

Block modulation is quantized for `int8` and `int8-convrot` only. The official
4-bit Ideogram 4 file stores it at 8 bits, so W4A8, W6A8, mixed and the other
formats leave it at source precision and select the remaining 170 linears.

To pin the official layer settings instead of the built-in policy, extract the
[exact recipe](comfy-org-recipes.md). The 4.6 repository is gated: accept its
licence on Hugging Face and run `hf auth login` first.

```sh
python scripts/read_comfy_org_recipe.py ideogram-ai/Ideogram-4.6-dev-Comfy \
  diffusion_models/ideogram_4.6_int8_convrot.safetensors --output ideogram46-recipe.json
```

The official 4.6 INT8 file also stores a per-block `comfy_attention.config`
asking ComfyUI for Kitchen INT8 attention. The converter does not write that
runtime setting; ComfyUI then uses its globally selected attention.

## Evidence

Read from headers on 2026-12-12: 4 at `2aa6c75c`, 4.6 at `d93b2476`. The 4.6
BF16 and INT8 files have identical weight names and shapes. Synthetic tests build
the installed ComfyUI model, check the full 34-block selection, convert a small
model for both versions, load it strictly and compare forwards with references.
No real checkpoint was converted; image quality, speed and LoRA behavior are not
established.
