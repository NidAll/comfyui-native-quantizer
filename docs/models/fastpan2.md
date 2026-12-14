# FastPAN2

Family: `fastpan2`. ComfyUI loads FastPAN2 with its PAN 2 class (`PAN2`,
`comfy/ldm/pan2`), built with `gate_compress` and the PDD output heads. The
family name and the `FastPAN2` alias exist only in this converter, so
`--architecture FastPAN2` works; `PAN2` still names the [PAN 2](pan2.md) family.

## Detection

A checkpoint that passes the shape-checked [PAN 2](pan2.md) signature and also
has `transformer_blocks.0.attn.to_gate_compress.weight` is FastPAN2. This is
the key ComfyUI reads to set `gate_compress`. The gate must be square
(`dim x dim`); any other shape is refused, because ComfyUI could not load it and
the names it shares with Lens must not route it there.

The PDD sigma grid lives in the safetensors metadata (`config`, under
`transformer.pdd_sigmas`). ComfyUI sizes `proj_out` from it (one head per grid
interval, 32 for FastPAN2), so the converter copies the source metadata
unchanged. Convert the ComfyUI-native single file, not the sharded diffusers
release: the diffusers names differ and this converter does not rename them.

## Selection

INT8 ConvRot follows the official Comfy-Org
[`fastpan2_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/PAN2/blob/main/diffusion_models/fastpan2_int8_convrot.safetensors),
read from its header. In each of the 44 joint blocks, 13 linears are quantized,
572 in total:

- attention `to_q`, `to_k`, `to_v`, `add_q_proj`, `add_k_proj`, `add_v_proj`,
  `to_out.0`, `to_add_out` and the VSA gate `to_gate_compress`;
- `ff.net.0.proj`, `ff.net.2`, `ff_context.net.0.proj` and `ff_context.net.2`.

Kept at source precision, as in the official file: the whole context refiner,
the patch and context embedders, the context type embedding, `adaln_t_table`,
per-block `norm1.linear` modulation and context scale-shift tables, QK norms,
`norm_out` and the PDD `proj_out`. Other formats use the same layer set.

Two differences from plain PAN 2 come from the official files: the gate is
quantized, and the context refiner is kept. The `pan2` family is unchanged and
still quantizes the refiner.

The official file also carries `transformer_blocks.0.comfy_attention.config`,
an attention-method setting that ComfyUI writes. The converter does not add it;
without it ComfyUI uses its default attention.

## Evidence

Header-shape tests show the selection equals the official 572 layers, with
bare and `model.diffusion_model.` names and with or without the curve-basis
time embedding. Tiny synthetic checkpoints convert and validate, keep the
`config` metadata, and keep protected tensors bit-identical. With
`COMFYUI_ROOT` set, further tests build ComfyUI's `PAN2(gate_compress=True)`
on the meta device and load converted layers strictly into a small model.

No FastPAN2 checkpoint was converted or run. Image quality, sparse (VSA)
attention, speed and memory are not measured.
