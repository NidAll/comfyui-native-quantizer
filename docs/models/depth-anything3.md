# Depth Anything 3

Family: `depth_anything3` (class `DepthAnything3`). Earlier releases refused it.
ComfyUI loads it as a diffusion-model `BaseModel` whose DINOv2 backbone creates
its linears through the model's operations.

Quantized: backbone encoder layers only,
`backbone.encoder.layer.N.(attention.attention.query|key|value|attention.output.dense|mlp.fc1|mlp.fc2|mlp.weights_in|mlp.weights_out)`,
with or without the `model.` root. Kept: patch embeddings, QK norms, layer
scales, the camera encoder/decoder (the camera branch reads its weight dtype
directly) and the DPT head.

Evidence: the installed ComfyUI `DepthAnything3Net` (small and large backbones)
built on the meta device is recognized by both detectors and the 72 / 144 encoder
linears are selected; an existing small-model header routes the same way. No
depth quality or speed was measured.
