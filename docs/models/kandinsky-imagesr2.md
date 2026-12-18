# Kandinsky-ImageSR-2.0

Family: `kandinsky_imagesr2` (`KandinskyImageSR2` and ComfyUI's `KandinskyImageSR`
are aliases). The policy covers the text-free baked visual DiT in two loaders:

- Stock ComfyUI registers `KandinskyImageSR` since commit 8c2306cc (2026-12-16,
  reviewed at 35788a33). It builds its Kandinsky 5 DiT with 26 `baked_timesteps`
  and loads only the current upstream layout below with split Q/K/V. Detection
  reports `native_loader: ComfyUI` for that layout. The quantizer writes the
  layer configs as header `_quantization_metadata`, which ComfyUI's loaders turn
  into the per-layer `.comfy_quant` tensors the vendor files carry inline.
- The separate `ComfyUI-Kandinsky-ImageSR2` node pack loads every layout below,
  including its own folded and fused `to_qkv` conversions. This quantizer does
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

Evidence: ComfyUI's `KandinskyImageSR` built on the meta device has the same
707 tensor names and shapes as the upstream BF16 transformer header, and routes
here with bare and prefixed keys. Its INT8 and default selections are the 300
block linears (Q/K/V, attention output and both feed-forwards in each of the 50
blocks) that the vendor `kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot` and
`-W4A8-ConvRot` files quantize; only their headers were read. A small synthetic
model (width 256, 2 blocks) converted to INT8 ConvRot loads strictly into
ComfyUI's class with mixed-precision ops and runs. The family's 0.03
reconstruction gate rejects W4A8 on those synthetic weights (about 0.07), so
only INT8 ConvRot has been converted for this class. Also: header fixtures for
all three modulation layouts and their shape boundaries, a synthetic `--validate`
conversion with byte-identical protected tensors, and routing of an existing
converted file's header to the same 200 block linears the pack's own
quantization script selects. No real checkpoint was converted for this policy,
and generation quality is not established here.
