# Direct3D-V3 and Direct3D-V3-1.1

Family: `direct3d_v3` (ComfyUI classes `Direct3DV3` and `Direct3DV3_1_1`,
`comfy/ldm/direct3d_v3`). Both versions use the same block and decoder names:

| Version | Blocks | Skip projections | Decoder channels | ComfyUI class |
| --- | --- | --- | --- | --- |
| 1.0 | 17 | blocks 9 to 16 | 8 | `Direct3DV3` |
| 1.1 | 22 | blocks 12 to 21 | 4 | `Direct3DV3_1_1` |

ComfyUI picks the class by block count and reads the decoder width from
`decoder.input_proj.weight`; the converter reports the same depth, decoder
channels and version (`1.0` or `1.1`). Within each version the 512, 1024 and 1536
checkpoints have identical tensor names and shapes, so the converter cannot tell
them apart and treats them the same way. Direct3D-V3-1.1 needs a ComfyUI that
includes commit [`6e6edc6`](https://github.com/Comfy-Org/ComfyUI/commit/6e6edc6617abd25c22ee730eee65404aa7dd7236).

The block names are also a complete Hunyuan3D 2.1 signature. The detector
therefore checks the decoder, patch embedding and block shapes together, and that
exactly the blocks after the middle one have a skip projection, and refuses a
file with missing or inconsistent tensors instead of calling it Hunyuan3D.

## Recipe

```sh
comfyquant direct3d_v3_1.1_1024_bf16.safetensors --no-config --format int8-convrot \
  --device cuda --target-runtime nvidia --max-memory 1G \
  --output direct3d_v3_1.1_1024_int8_convrot.safetensors --validate
```

The same command works for the 1.0 files. It selects the same linears, with
256-wide groups, as the official INT8 ConvRot files in
[Comfy-Org/Direct3D-v3](https://huggingface.co/Comfy-Org/Direct3D-v3): 207 for
1.0 and 264 for 1.1.

| Part | Linears |
| --- | --- |
| Every block (17 or 22) | `attn1` and `attn2` `to_q/to_k/to_v/out_proj`, `mlp.fc1/fc2`, `adaLN_modulation.1` |
| Blocks after the middle one (8 or 10) | `skip_linear` |
| 2 decoder blocks | `attn1` `to_q/to_k/to_v/out_proj`, `compact_proj`, `compact_unproj` |

The patch and timestep embedders, norms, decoder input and final layers, and the
decoder's narrow MLPs and wide per-voxel modulation keep source precision, as
in the official files.

Block modulation is quantized for `int8` and `int8-convrot` only. There is no
official lower-bit file to follow, so W4A8, W6A8, mixed and the other formats
leave it at source precision and select the remaining 190 (1.0) or 242 (1.1)
linears.

The official INT8 files also store a `comfy_attention.config` for every attention
layer, asking ComfyUI for Kitchen INT8 attention. The converter does not write
that runtime setting; ComfyUI then uses its globally selected attention.

The DINOv3 image encoder ships as a separate file and is not covered here.

## Evidence

1.0: read from headers on 2026-12-12 at revision `8ee89693`, for all three
resolutions, against ComfyUI `35415aed`. The real 512 checkpoint was also converted
to INT8 ConvRot: 2.49 GB became 1.35 GB and all 207 layers loaded. In ComfyUI's
sampler, one test mesh refined without an image stayed within 0.2% (SDF relative
L2) of the FP16 model, closer than the same FP16 weights run in BF16.

1.1: read on 2026-12-17 from the header page of
`direct3d_v3_1.1_1024_int8_convrot.safetensors` (revision `8dbc8356`) and the
file sizes of all six 1.1 files, against ComfyUI `54b3ffae`. The page shows 22
blocks, skip projections in blocks 12 to 21, quantized block 0 attention, MLP
and modulation, quantized decoder compact projections, and source-precision
embedders, decoder input, output, MLPs and modulation. The page does not expand
every tensor, so the full set was checked by size: ComfyUI's 22-block,
4-channel layout has 1,520,914,389 parameters, which matches the 3,041,896,250-byte
BF16 file to within its header, and storing the 264 selected linears as INT8 with
per-row scales matches the 1,581,910,690-byte INT8 file to within 119 KB of
header and attention settings (1.0: 99 KB). Leaving any selected linear in BF16
would move the size by at least 2.3 MB, and quantizing any other linear by at
least 0.78 MB. The only linears too small to show in the size are the decoder's
4-channel MLPs, input and output projections; the page shows them in BF16, and
their widths cannot hold 256-wide ConvRot groups. The three 1.1 resolutions have
equal sizes.

Synthetic tests build the installed ComfyUI model for both versions, check the full
17- and 22-block selections, confirm that ComfyUI picks `Direct3DV3_1_1` for the
22-block layout, convert small odd- and even-depth models to INT8 ConvRot and W4A8,
load them strictly and compare conditional and unconditional forwards with the
unquantized model.

Not established: any real 1.1 conversion, 1.1 mesh quality with or without an
image, the 1.0 1024 and 1536 models, lower-bit formats, speed and memory use.
