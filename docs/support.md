# Compatibility and evidence

Format serialization, architecture selection, native loading, execution and
model quality are separate capabilities. Registry coverage does not certify every
model/format/backend combination.

## Dependencies

| Component | Requirement |
| --- | --- |
| Python | 3.12–3.13 |
| Core | NumPy >=1.24 and safetensors >=0.4.3 |
| Compute | Environment-supplied PyTorch; CPU CI uses 2.11.0 |
| Kitchen extra | comfy-kitchen >=0.2.36,<0.3 with the requested layout APIs |
| W6A8 consumer | Explicit Kitchen six-bit API and ComfyUI registration of `w6a8_int8` |
| W5A8, W3A8 consumer | comfy-kitchen >=0.2.42 and ComfyUI >=0.47.0 (`w5a8_int8`, `w3a8_int8`); W3A8 is experimental |
| Hub input | Optional `hub` extra; downloads require explicit input options |

Lightweight imports, help and catalogs work without PyTorch. GPU builds must
match the intended backend and consumer. A supported file format may need a
separately installed architecture loader. See [Iris](models/iris.md) and
[Kandinsky 6](models/kandinsky6.md) for extension-specific contracts, and
[Jeveration](models/jeveration.md), [LLaDA-Image](models/llada-image.md),
[Unlimited-SVG](models/unlimited-svg.md) and [Audio8](models/audio8.md) for
node-pack families. Pack consumer tests run when `COMFYUI_ROOT` is set and the
pack is installed under `custom_nodes`; otherwise they are skipped by name.

[Flux 3 Klein](models/flux3-klein.md) uses the native `Flux3` loader and the
experimental `flux3` policy. It is distinct from Flux 2 Klein; synthetic policy,
serialization and block-loading evidence does not establish generation quality.

## Coverage

| Surface | Regression evidence | Evaluation still needed |
| --- | --- | --- |
| CLI/API | Options, lazy imports, exit codes, config precedence and installed wheel smoke | Additional platform/environment combinations |
| Checkpoint integrity | Protected tensors, source identities, corruption, failed gates, interrupted writes and atomic publication | Full-size operational workloads |
| Quantized formats | Synthetic encoding, packing, independent reconstruction, metadata and output verification | Every model/consumer/backend combination |
| MSE optimization | Native-grid scoring, both objectives, baseline fallback, bounded paths, calibration and resume | Representative model calibration and output quality |
| Adaptive mixed planning | Held-out p95 gates, W6/INT8 references, measured paired exchanges, whole-file limits and bounded reuse | Representative full-model quality and end-to-end speed |
| Native integer runtime | Configured consumer load/save, device movement, forwards and graph probes | Dynamic model shapes, offload, LoRA and complete generation |
| NVFP4/MXFP8 | Encoding/decoding, CPU consumer loading and FP32 CUDA encoding | Accelerated inference and full-workflow behavior |
| Architecture policies | Independent signatures, variant separation, selection and precision guards | Real checkpoint and workflow acceptance per architecture |
| Iris | Tiny complete native forward and aligned projection dispatch | Full-checkpoint quality, workload memory and adapter behavior |
| Kandinsky 6/SR | Native namespaces, dimensions and protected-tensor conversion fixtures | Complete extension forwards and audio/video/SR quality |
| FastPAN2 | Selection equal to the official INT8 header; synthetic conversion keeps the PDD `config` metadata; optional ComfyUI tests build its model and load converted layers strictly | Real-checkpoint conversion, sparse attention, image quality and speed |
| PAN 2, SAM 3/3.1, Depth Anything 3 | ComfyUI meta-device models and existing headers route to the intended block linears | Real-checkpoint conversion, loading and output quality |
| Ideogram 4/4.6, ACE Music V1 Flash | Selection equal to the official INT8 headers; small synthetic models or blocks loaded strictly and run through ComfyUI's own classes | Real-checkpoint conversion, image/audio quality and speed |
| Direct3D-V3 and V3-1.1 | Selection equal to the official INT8 headers of both versions; small synthetic models loaded strictly and run through ComfyUI's own class; the real V3 512 model converted to INT8 and compared on one mesh without an image | Image-guided mesh quality, V3 1024/1536 models, any real 1.1 checkpoint, and speed |
| SDForcer | Selection equal to the official INT8 file (header view plus file-size arithmetic); ComfyUI's `Trellis2` built on the meta device; a small synthetic model converted to INT8 ConvRot and W4A8, loaded strictly and run through all four stages | Real-checkpoint conversion, mesh and texture quality, speed and memory |
| Kandinsky-ImageSR-2.0 | ComfyUI's `KandinskyImageSR` built on the meta device matches the upstream BF16 header and selects the same 300 linears as the vendor INT8/W4A8 ConvRot headers; a small synthetic model converted to INT8 ConvRot loads strictly and runs through ComfyUI's class; header fixtures for the pack-only layouts | Real-checkpoint conversion, W4A8 and other non-INT8 formats (the family's 0.03 gate rejects them on synthetic weights), image quality and speed |
| SenseNova U1.6 | Selection equal to the official INT8 header for the 42-layer layout; small synthetic conversions to INT8 ConvRot and W4A8 with inline layer configs | Loading in ComfyUI, real-checkpoint conversion, image quality and speed |
| Node-pack families | Tiny checkpoints loaded through the Jeveration, LLaDA-Image, Unlimited-SVG and Audio8 packs' own loader code; Zonos3 and Qwen3-TTS are detection-only | Full-model conversion and generation in each pack |

Current checks and commands are in [validation](release-validation.md).
Unevaluated combinations remain experimental. Reconstruction gates measure
weight or sampled activation error; they do not guarantee perceptual quality.

W3A8 to W6A8 and mixed resume only matching jobs; `--allow-budget-change` lets the
memory budget differ. Other formats restart atomically.
Original dimensions are preserved. Odd-row fallback and graph limitations are
covered in [W6A8](w6a8.md). Working-memory budgets do not describe total process
memory or inference residency.

## Making runtime or quality claims

Preserve the source, validate the output, load it in the intended consumer,
execute representative forwards/generations and compare output quality. Record
software/consumer revisions and reproducible inputs. Measure throughput, memory,
offload and adapters separately when advertising those capabilities. A passing
synthetic test or static kernel capability is insufficient for a model-level
claim. Public releases also require the configured CI and installed-distribution
checks in the [release process](releasing.md).
