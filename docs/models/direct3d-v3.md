# Direct3D-V3

Family: `direct3d_v3` (ComfyUI classes `Direct3DV3` and `Direct3DV3_1_1`,
`comfy/ldm/direct3d_v3`). Within each version the 512, 1024 and 1536 checkpoints
have identical tensor names and shapes, so the converter cannot tell them apart
and treats them the same way.

Direct3D-V3-1.1 uses the same model class and tensor names. It has 22 blocks
instead of 17 and a 4-channel decoder instead of 8, so its compact projections are
2048 wide instead of 4096. ComfyUI reads both numbers from the file (`depth` and
`decoder_channels`) and picks `Direct3DV3_1_1` for 22 blocks. The selection
patterns do not depend on the block count, so one family covers both versions.

The block names are also a complete Hunyuan3D 2.1 signature. The detector
therefore checks the decoder, patch embedding and block shapes together, and
refuses a file with missing or inconsistent tensors instead of calling it
Hunyuan3D. It also counts the blocks and requires `skip_linear` on exactly the
blocks after the middle one, where ComfyUI builds them (9 to 16 in V3, 12 to 21
in 1.1); a missing or misplaced skip projection is refused. Detection reports the
block count, decoder channels and, for 17 or 22 blocks, the version (`1.0` or
`1.1`), which the CLI prints and the output metadata records as `model_variant`.

## Recipe

```sh
comfyquant direct3d_v3_1024_fp16.safetensors --no-config --format int8-convrot \
  --device cuda --target-runtime nvidia --max-memory 1G \
  --output direct3d_v3_1024_int8_convrot.safetensors --validate
```

The same command works for the 1.1 files. It selects the same linears as the
official INT8 ConvRot files in [Comfy-Org/Direct3D-v3](https://huggingface.co/Comfy-Org/Direct3D-v3):
207 for V3, with 256-wide groups, and 264 for V3-1.1.

| Part | Linears |
| --- | --- |
| Every block (17 in V3, 22 in 1.1) | `attn1` and `attn2` `to_q/to_k/to_v/out_proj`, `mlp.fc1/fc2`, `adaLN_modulation.1` |
| Blocks after the middle one (9 to 16 in V3, 12 to 21 in 1.1) | `skip_linear` |
| 2 decoder blocks | `attn1` `to_q/to_k/to_v/out_proj`, `compact_proj`, `compact_unproj` |

The patch and timestep embedders, norms, decoder input and final layers, and the
decoder's 8-channel MLPs and wide per-voxel modulation keep source precision, as
in the official files.

Block modulation is quantized for `int8` and `int8-convrot` only. There is no
official lower-bit file to follow, so W4A8, W6A8, mixed and the other formats
leave it at source precision and select the remaining 190 linears (242 for 1.1).

The official V3 INT8 files also store a `comfy_attention.config` for every attention
layer, asking ComfyUI for Kitchen INT8 attention. The 1.1 files have none. The
converter does not write that runtime setting; ComfyUI then uses its globally
selected attention.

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

Direct3D-V3-1.1 headers (all six 1.1 files) were read on 2026-12-16 at revision
`87eb28ef`, against ComfyUI `4cd0211e`. Synthetic tests build the full 22-block,
4-channel model, check that ComfyUI picks `Direct3DV3_1_1` and that the selection
equals the official 264 layers, and convert a small 4-block, 4-channel model (an even
depth, as in 1.1) to INT8 ConvRot and W4A8, then load it strictly and compare forwards
with the unquantized model. No 1.1 checkpoint was converted, so its mesh quality is
not established.
