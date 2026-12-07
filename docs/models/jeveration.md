# Jeveration

Family: `jeveration`. Single-file `comfy-jeveration-v1` builds for the
separate `ComfyUI-Jeveration` node pack: a Qwen3.5-4B trunk under `lm.model`,
JeverationHeads under `jev`, the vision tower under `lm.visual`, codec
decoders, CLIP text and an embedded tokenizer tensor. The pack keeps its own
conversion script; this policy only offers an alternative using existing codecs.

Detection needs the trunk embedding and first norm, `jev.z_in`,
`jev.head.blocks.0.qkv` and `jev.code_wide` with consistent widths.

Quantized: trunk `self_attn.(q|k|v|o)_proj`, DeltaNet
`linear_attn.(in_proj_qkv|in_proj_z|out_proj)`, MLP `gate/up/down_proj`, and the
JeverationHeads block `qkv`, `proj`, `mlp.0`, `mlp.2`. Kept: the vision tower,
token embeddings, DeltaNet `in_proj_a/b`, conv, decay and norm tensors, every
other `jev` tensor, decoders, CLIP text and `tokenizer.qwen_json`. Source
metadata (format, config, prompt ids) is copied unchanged.

The pack loader reads per-layer `.comfy_quant` tensors, so this family writes
that transport even though its names have no `model.` root. Use `int8` or
`int8-convrot` (`--full-precision-matmul` is optional); the pack's own W4A8 trial
did not meet its quality bar.

Evidence: a tiny Qwen3.5 trunk from ComfyUI plus head-block tensors is converted
and loaded through the pack's `build_ops` with the loader's own `strict=False`
rule (only `.comfy_quant` may be missing, nothing unexpected); quantized layers
match their source within int8 error. The full source-derived key list selects
the expected 200 trunk and 32 head linears. No full model was converted or run.
