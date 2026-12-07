# Kandinsky-ImageSR-2.0

Family: `kandinsky_imagesr2` (`KandinskyImageSR2` is an alias). The policy covers
the text-free baked visual DiT that the separate `ComfyUI-Kandinsky-ImageSR2`
node pack loads. Stock ComfyUI does not register this model; this quantizer does
not install or modify that loader.

Detection requires the complete visual signature with consistent shapes
(embedding, output projection, cross-attention bias table, QK norm, feed-forward
and attention widths) and one of three modulation layouts:

| Layout | Tensors | Notes |
| --- | --- | --- |
| Folded (converted native files) | `visual_transformer_blocks.N.modulation_table` `[T, 6, D]` | `T` must match the bias table rows |
| Raw first upstream release | `visual_modulation.out_layer.weight` `[9D, t]` plus `time_embed_table` `[T, t]` | The pack folds these on load |
| Current upstream release | `visual_modulation_table` `[T, 6D]` plus `time_embed_table` `[T, t]` | The pack upcasts and folds on load |

Fused `to_qkv` and split `to_query/to_key/to_value` attention are both accepted.
Text/audio embeddings or a pooled bias route elsewhere (Kandinsky 6 families).

Quantized: block attention projections (`to_qkv`, or Q/K/V, and `out_layer`) and
feed-forward `in_layer/out_layer`. Kept at source precision: visual embeddings,
the output layer, every modulation form, `time_embed_table`,
`xattn_bias_table`, QK norms and biases. Selected linears also require N
divisible by 16 and K by 256 (`linear_alignment`).

```sh
comfyquant imagesr2.safetensors --no-config --inspect --json
comfyquant imagesr2.safetensors --no-config --format int8-convrot --dry-run
comfyquant imagesr2.safetensors --no-config --format int8-convrot \
  --output imagesr2-int8.safetensors --validate
```

Evidence: header fixtures for all three modulation layouts and their shape
boundaries, a synthetic `--validate` conversion with byte-identical protected
tensors, and routing of an existing converted file's header to the same 200
block linears the pack's own quantization script selects. No real checkpoint
was converted for this policy, and generation quality is not established here.
