# Unlimited-SVG

Family: `unlimited_svg`. Checkpoints for the separate `ComfyUI-Unlimited-SVG`
node pack: SAM and CLIP vision towers, a projector and a DeepSeek-style MoE
decoder, with `lm_head` at the root and embedded `config_json` /
`tokenizer_json` tensors. Detection follows the pack's own format check and also
needs a first-layer attention projection with consistent widths.

Quantized: decoder `self_attn.qkv_proj/o_proj`, the dense layer's
`mlp.gate_up_proj/down_proj`, `shared_experts.gate_up_proj/down_proj`, and SAM /
CLIP block linears. This matches the pack's published hybrid selection apart
from the routed experts.

Kept: routed 3D expert banks (`mlp.experts.*`). The pack quantizes them with a
zero-padded MoE codec this quantizer does not implement, so they stay at source
precision. Also kept: the router, embeddings, `lm_head`, projector, norms and
the embedded config/tokenizer. With the default ConvRot group (256) the dense
`down_proj` (K = 6848) also stays at source precision. In raw upstream layouts
only names the loader does not fuse (`o_proj`, `down_proj`, vision) can match.

Evidence: a tiny native checkpoint built from the pack's own modules is
converted and loaded by the pack's `load_unlimited_svg_model` on CPU; quantized
layers match the source within int8 error and the banks are byte-identical. The
existing hybrid file's header routes to the same layer families. Use the pack's
script for its MoE codecs.
