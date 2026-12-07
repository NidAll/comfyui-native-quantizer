# SAM 3 and SAM 3.1

Families: `sam3` (class `SAM3`) and `sam31` (class `SAM31`, identified by
`propagation_convs`). Earlier releases refused both as unsupported. ComfyUI
builds these models through `BaseModel`, whose operations switch to mixed
precision when the checkpoint carries quantization metadata.

Quantized: only the vision trunk ViT blocks,
`detector.backbone.vision_backbone.trunk.blocks.N.(attn.qkv|attn.proj|mlp.fc1|mlp.fc2)`.
Kept: the detector transformer (its fused `in_proj_weight` is split by ComfyUI
at load time), geometry encoder, segmentation head, scoring, necks, the language
backbone and the whole tracker.

Evidence: the installed ComfyUI `SAM3Model` built on the meta device selects
exactly the 128 trunk linears; an existing trunk-int8 SAM 3.1 header routes to
`sam31` with the same selection. Segmentation quality is not measured here.
