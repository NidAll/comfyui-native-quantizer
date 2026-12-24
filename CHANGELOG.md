# Changelog

## Unreleased

- Add the `sdforcer` family for SDForcer (ComfyUI `Trellis2` with `ml_adapter`). INT8
  ConvRot selects the same 930 linears as the official Comfy-Org file, including the
  block image projections; the 2050-wide ones of `img2shape_512` stay at source
  precision. SDForcer files were previously taken for plain Trellis2, which left 90 of
  those linears floating. A file with the adapter and other missing or mismatched
  tensors is refused. `trellis2` selection is unchanged.

## 2.3.0

First stable 2.3 release. It includes everything from the release candidates below. Tensor
data is unchanged from 2.3.0rc4 on the tested files; unfinished jobs from a release
candidate do not resume. Changes since 2.3.0rc4:

Robustness:

- `--verify-output` compares the recorded payload hash for every W3A8 to W6A8 and mixed
  file. It used to skip W4A8 and mixed files, so a flipped bit could pass. A planned
  output without its hash now fails; files from other tools are reported as unrecorded.
- Native formats (INT8, W4A4, FP8, NVFP4, MXFP8) are decoded from disk by independent
  decoders and compared with the source before publication: a representative set by
  default, every layer with `--validate`.
- Publishing works on drives without hard links (exFAT, many network shares) and still
  never replaces a file that appears meanwhile. The output folder is tested before work starts.
- Memory and disk limits are checked while planning, so `--dry-run` reports them. NVFP4
  and MXFP8 name the `--max-memory` they need. The native formats ask for about the size
  of the output instead of three times the input, and W3A8 to W6A8 and mixed runs, which
  had no check, ask for twice the output.
- Running out of memory ends with a clear message, a smaller budget to try and a
  `completion` event. W3A8 to W6A8 and mixed runs save their journal first.
- `--allow-budget-change` lets `--resume` continue under another `--max-memory`. The
  output records both budgets. Without the flag a changed budget is still refused.
- Ctrl-C, SIGTERM and SIGHUP keep every finished layer of a resumable run and remove
  temporary folders. The journal is also saved every 30 seconds.
- Sharded models in the Hugging Face cache are accepted. Index entries may link to files
  in their own repository's `blobs` folder; other links outside the model stay refused.

Performance, with byte-identical tensors on the tested fixtures:

- Mixed planning rejects candidates that are clearly above the layer gate from 256 sampled
  rows. Accepted candidates are always measured in full. Estimates are marked in reports.
  On a GPU this applies only to layers too large to encode in one pass within
  `--max-memory`; for smaller ones sampling costs more than it saves.
  Accepted encodings are kept for the final write, within an eighth of the memory budget,
  for every profile; only `adaptive` did this before.
- W4A8 code assignment uses precomputed decision boundaries.
- Native formats write their payload once instead of three times, planned formats twice.

## 2.3.0rc4

- Direct3D-V3 detection now refuses a file whose `skip_linear` projections are
  missing or not on the blocks after the middle one, and reports the block count,
  decoder channels and version (`1.0` or `1.1`, recorded as `model_variant`).
- `kandinsky_imagesr2` now also covers stock ComfyUI's `KandinskyImageSR` (added upstream
  in ComfyUI 8c2306cc), which loads the upstream split-Q/K/V `visual_modulation_table`
  layout the family already detected. Selection is unchanged: the same 300 block linears
  as the vendor INT8 ConvRot file. Detection reports `native_loader: ComfyUI` for that
  layout; folded, raw-linear and fused `to_qkv` files still need the ComfyUI-Kandinsky-ImageSR2 pack.
- `direct3d_v3` now also covers Direct3D-V3-1.1 (ComfyUI `Direct3DV3_1_1`: 22 blocks,
  4 decoder channels). INT8 ConvRot selects the same 264 linears as the official
  Comfy-Org 1.1 files; other formats select 242. V3 selection is unchanged.
- Add the `fastpan2` family for FastPAN2 (ComfyUI `PAN2` with the VSA gate
  `to_gate_compress`). INT8 ConvRot selects the same 572 linears as the official
  Comfy-Org file: joint attention including the gate and both feed-forwards; the
  context refiner stays at source precision. FastPAN2 files were previously taken
  for plain PAN 2, which left the gates floating and quantized the refiner. A
  PAN 2 file whose gate is not square is now refused.
- `pan2` now keeps the context refiner at source precision, as the official
  Comfy-Org PAN 2 INT8 ConvRot file does: 528 linears instead of 552. Unfinished
  `pan2` jobs started before this change will not resume.
- Add `--format w5a8` (five-bit weights, about 35% of BF16) and the experimental
  `--format w3a8` (three-bit weights, about 22%), ComfyUI's native `w5a8_int8` and
  `w3a8_int8`. Both need comfy-kitchen 0.2.42+ and ComfyUI 0.47.0+ and support
  validation, MSE optimization, streaming and resume. Mixed planning does not select
  them. W4A8 and W6A8 tensors and resumable jobs are unchanged.
- Correct the hardware advice for RTX 20, GTX 16 and T4: from comfy-kitchen 0.2.43
  these GPUs accelerate W3A8 to W6A8. The runtime check, output metadata and reports
  said SM 8.0 was required.
- The six-bit helpers of the legacy Python facade (`pack_w6`, `w6a8_api_available`
  and similar) became `pack_codes`, `width_api_available` and so on, with the format
  or bit width as an argument. `native_quantizer.api` is unchanged.
- Add a guide to choosing a format by GPU, a public `AGENTS.md`, and two agent skills:
  `comfyquant` for converting models and `comfyui-quantizer-architecture` for adding families.
- Match `sensenova_u15` to Comfy-Org's SenseNova U1.6 INT8 ConvRot file: 590 weights,
  adding the generation MLP (`mlp_mot_gen`), and for INT8 only the token embedding and
  output head. Other formats select the 588 linears. Layer configs are now written
  inline, because ComfyUI renames SenseNova keys before it reads header metadata
  (from reading its loader, not tested), so earlier output may not have loaded correctly.
- Add the `direct3d_v3` family for Direct3D-V3 (512, 1024 and 1536). INT8 ConvRot
  selects the same 207 linears as the official Comfy-Org files; other formats keep
  block modulation at source precision. These files were previously taken for
  Hunyuan3D 2.1.
- Add the `ace_music_flash` family for ACE Music V1 Flash. The bundled checkpoint
  was previously taken for a plain Qwen3.5 text encoder. With `--components all`
  INT8 ConvRot selects the same 600 linears as the official Comfy-Org file.
- Recognize Ideogram 4.6 in `ideogram4`, report the version and refuse incomplete
  reference-image tensors. INT8 and INT8 ConvRot output for Ideogram 4 and 4.6 now
  also quantizes block modulation, matching the official 204-layer files; every
  other format still keeps it at source precision.
- Extract exact recipes from the first-party Ideogram 4.6 repack, including its
  gated access through the user's own Hugging Face login.
- Keep the small recurrent `in_proj_a/b` controls of Qwen3.5 text encoders at
  source precision when they are bundled in a diffusion checkpoint, as standalone
  encoders already did. Unfinished W4A8/W6A8/mixed jobs for Ideogram 4 and
  Qwen-style text encoders cannot resume across this change; others are unaffected.
- Remove the optional Textual frontend (Quantizer Studio); the CLI and the
  Python API are the only interfaces.
- Speed up conversion I/O without changing output bytes: hash source shards in
  parallel, overlap native source hashing with encoding, copy payloads in the
  kernel, write passthrough tensors straight to the spool, compute the final
  output digest alongside the payload re-check, and drop an unused full-output
  hash in the planned engine. W4A8 codebook search uses int32 indices.
- Start tensor data on a 4 KiB boundary by padding the safetensors header with
  JSON whitespace. Copy-on-write filesystems (btrfs, XFS reflink) can then
  share the payload when it is copied into the final file and the planned
  engine's validation copies, instead of rewriting it. Payload bytes, tensor
  offsets and metadata are unchanged; files grow by under 4 KiB. Staged
  W4A8/W6A8/mixed temp files from earlier versions still resume.
- Split the planned and native conversion drivers into phase functions with a
  shared request context and one low-compression threshold rule; outputs,
  reports and error behavior are unchanged.
- Add the experimental `kandinsky_imagesr2` policy for the
  ComfyUI-Kandinsky-ImageSR2 pack: folded, raw-linear and current upstream
  `visual_modulation_table` layouts, fused or split attention; modulation,
  bias tables and boundaries stay at source precision.
- Add the `pan2` family (ComfyUI `PAN2`) with shape checks that keep it apart
  from Lens; route `MiniMaxH3Image` to `minimax_h3` (image files have no audio
  stream) and `WAN22_RelayVSR` to `wan`.
- SAM 3/3.1 and Depth Anything 3 are now experimental instead of refused: only
  the SAM vision-trunk and DINOv2 backbone-encoder linears are quantized.
- Add node-pack families using existing codecs: `jeveration`, `unlimited_svg`
  (routed MoE banks stay at source precision; their padded codec is not
  implemented), `llada_image` (int8 only) and `audio8` (int8, or ConvRot group
  64). `zonos3` and `qwen3_tts` are detected but refused, because their packs
  need their own metadata and codecs.
- Policies can request inline `.comfy_quant` layer tensors
  (`inline_layer_config`) for bare-named checkpoints whose pack loaders read
  only that transport.
- Evidence for these families is header fixtures, ComfyUI models built on the
  meta device, existing local headers and tiny synthetic checkpoints loaded
  through each pack's own loader code. No real checkpoint was converted for
  them and generation quality is not established.

- Add native Fibo2/MOSS-Image policies and correct fused Ming attention, nested
  Qwen encoder detection and Trellis2/Pixal3D block selection.
- Add exact, offline Comfy-Org reference recipes with per-layer 16/64/256
  ConvRot settings, strict layout/quality gates and a metadata-only extractor.

- Add the conservative MiniCPM-V 4.7 1B INT8 ConvRot recipe, complete model
  detection and protected vision/recurrent/boundary tensors for the separate
  ComfyUI-Anima-Prompt-Architect consumer.

- Fix nondefault W6A8 group-size accounting and parameter-weighted promotions;
  add bounded feasibility repair when greedy allocation exhausts a budget.
- Add opt-in adaptive planning with disjoint calibration rows, per-layer p95
  output gates, measured paired precision exchanges and W6A8/INT8 references.
- Add whole-file compression limits, mixed INT8 ConvRot, workload-aware v3
  costs with BF16 baselines, stratified capture and bounded encoding/codebook reuse.
- Bind mixed resume identity to calibration, planner/cost/reference settings and
  validate rotated INT8 independently through serialization and native forwards.
- Add a separate experimental native Flux 3 Klein policy with complete
  shape-checked detection, fused/split QKV and step-distilled flow-map layouts.
- Select image/reference/text/joint block linears while preserving boundary
  projections, modulation, embeddings and norms; add bounded conversion and
  native block-loading regression coverage.

## 2.3.0rc3

- Add optional MSE scale/clipping and least-squares optimization across native
  quantized formats and mixed candidates, preserving default encoders and native
  inference contracts.
- Support weight, recorded-activation and automatic objectives through CLI, API
  and configuration, including bounded conversion and validation.
- Bind optimizer settings and selected calibration contents to resume identity;
  preserve valid journals when a resume request is rejected.
- Use Kitchen's FP32 eager block encoding on CUDA for NVFP4/MXFP8 without rounding
  source weights to half precision.
- Add synthetic accuracy/conversion/memory benchmarks and native consumer/CUDA
  regressions.
- Rewrite the README around conversion, MSE, native formats and the Python API.
- Group CPU/CUDA regressions under `tests/` and architecture guides under
  `docs/models/`; discover tests through the maintained check runner.
- Consolidate dependency declarations in `pyproject.toml` and generate custom
  architecture templates through the CLI.

See [MSE optimization](docs/mse-optimization.md) for controls and numerical limits.
Published versions and source history are available in the repository's
[releases](https://github.com/NidAll/comfyui-native-quantizer/releases).
