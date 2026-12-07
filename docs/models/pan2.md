# PAN 2

Family: `pan2` (ComfyUI class `PAN2`, `comfy/ldm/pan2`). ComfyUI's own loader
builds every block linear through the model's operations, so the standard
mixed-precision path reads the output.

Detection mirrors ComfyUI's keys (`x_embedder`, per-block
`scale_shift_table_context`, `ff` and `ff_context` SwiGLU inputs) plus
`attn.add_q_proj`, with shape checks (`table == 6 * dim`, square added
projections). The shared `attn.norm_added_q` name therefore cannot route a PAN 2
file to Lens. The curve-basis variant (`adaln_t_table`, no time embedder) uses
the same policy.

Quantized: joint-block `to_q/to_k/to_v`, `add_q/k/v_proj`, `to_out.0`,
`to_add_out`, `ff` and `ff_context` SwiGLU linears, and the context refiner's
attention and SwiGLU linears. Kept: patch, time and context embedders, the
context type embedding, per-block `norm1.linear` modulation and context
scale-shift tables, QK norms, `norm_out`, `proj_out` and `adaln_t_table`.

Evidence: the installed ComfyUI model built on the meta device (both variants)
is recognized by ComfyUI and by this detector, and every intended block linear
is selected; header fixtures cover the Lens collision; a synthetic conversion
validates. No PAN 2 checkpoint was converted or run.
