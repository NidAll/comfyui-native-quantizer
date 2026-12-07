# LLaDA-Image

Family: `llada_image`. The DiT for the separate `LLaDa-Image_ComfyUI` node pack
(Lumina-style blocks with split Q/K/V, noise/context/sigvq refiners and
semantic/sigvq embedders, no QK-norm weights). Detection needs the
`all_x_embedder.1-1` / `all_final_layer.1-1` pair, first-layer attention and
SwiGLU shapes, `cap_embedder.1` and a semantic or sigvq embedder, and refuses
a `k_norm` weight (Lumina 2 / Z-Image).

Quantized: attention `to_q/to_k/to_v/to_out.0` and SwiGLU `w1/w2/w3` in the main
layers and all three refiners. Kept: embedders, pad tokens, `t_embedder`,
`adaLN_modulation` and the final layer.

The pack's int8 loader accepts only `int8_tensorwise` (optionally ConvRot) with
scalar or per-row scales, read from per-layer `.comfy_quant` tensors, so this
family writes that transport. Use `int8` or `int8-convrot`; W4A8/W6A8 output
would not load there.

Evidence: a tiny transformer built from the pack's model class is converted with
both formats and loaded by the pack's `_load_transformer_int8`; every quantized
layer binds to the pack's int8 linear and matches the source within int8 error.
The full source-derived key list selects all 252 block linears.
