# Audio8

Family: `audio8`. `audio8.singlefile.v1` bundles for the separate
`ComfyUI-Audio8` node pack (ArkTTS slow and fast transformers under `model.`, a
`codec.` tower and an embedded `_assets.tokenizer_json`). Source metadata
(`audio8.format`, `audio8.config`, the tokenizer checksum) is copied unchanged.

Quantized: slow-transformer `attention.wqkv/wo` and `feed_forward.w1/w2/w3`,
the pack's default `int8` profile. Kept: the fast transformer, embeddings,
`fast_project_in`, `fast_output`, norms, the codec and the tokenizer asset.

The 896-wide model is not a multiple of 256: use `--format int8`, or
`--format int8-convrot --int8-convrot-groupsize 64`. With the default group the
selected layers stay at source precision. Gate and up projections share one
shape, so they are always quantized together, which the pack's
`FeedForward.fuse` requires.

Evidence: a tiny bundle is converted with both settings, accepted by the pack's
`artifact.inspect`, loaded with `strict=True` into its `Audio8Model` with
mixed-precision operations, fused, and the fused and attention layers match the
source within int8 error. No speech was generated.
