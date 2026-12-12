# Direct3D-V3

Family: `direct3d_v3` (ComfyUI class `Direct3DV3`, `comfy/ldm/direct3d_v3`). The
512, 1024 and 1536 checkpoints have identical tensor names and shapes, so the
converter cannot tell them apart and treats them the same way.

The block names are also a complete Hunyuan3D 2.1 signature. The detector
therefore checks the decoder, patch embedding and block shapes together, and
refuses a file with missing or inconsistent tensors instead of calling it
Hunyuan3D.

## Recipe

```sh
comfyquant direct3d_v3_1024_fp16.safetensors --no-config --format int8-convrot \
  --device cuda --target-runtime nvidia --max-memory 1G \
  --output direct3d_v3_1024_int8_convrot.safetensors --validate
```

This selects the same 207 linears, with 256-wide groups, as the official INT8
ConvRot files in [Comfy-Org/Direct3D-v3](https://huggingface.co/Comfy-Org/Direct3D-v3):

| Part | Linears |
| --- | --- |
| 17 blocks | `attn1` and `attn2` `to_q/to_k/to_v/out_proj`, `mlp.fc1/fc2`, `adaLN_modulation.1` |
| Blocks 9 to 16 | `skip_linear` |
| 2 decoder blocks | `attn1` `to_q/to_k/to_v/out_proj`, `compact_proj`, `compact_unproj` |

The patch and timestep embedders, norms, decoder input and final layers, and the
decoder's 8-channel MLPs and wide per-voxel modulation keep source precision, as
in the official files.

Block modulation is quantized for `int8` and `int8-convrot` only. There is no
official lower-bit file to follow, so W4A8, W6A8, mixed and the other formats
leave it at source precision and select the remaining 190 linears.

The official INT8 files also store a `comfy_attention.config` for every attention
layer, asking ComfyUI for Kitchen INT8 attention. The converter does not write
that runtime setting; ComfyUI then uses its globally selected attention.

The DINOv3 image encoder ships as a separate file and is not covered here.

## Evidence

Read from headers on 2026-12-12 at revision `8ee89693`, for all three
resolutions, against ComfyUI `35415aed`. Synthetic tests build the installed
ComfyUI model, check the full 17-block selection, convert a small model to INT8
ConvRot and W4A8, load it strictly and compare conditional and unconditional
forwards with the unquantized model.

The real 512 checkpoint was also converted to INT8 ConvRot: 2.49 GB became 1.35 GB
and all 207 layers loaded. In ComfyUI's sampler, one test mesh refined without an
image stayed within 0.2% (SDF relative L2) of the FP16 model, closer than the same
FP16 weights run in BF16. Image-guided results, other meshes, the 1024 and 1536
models and lower-bit formats are not established.
