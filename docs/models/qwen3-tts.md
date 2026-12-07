# Qwen3-TTS (detection only)

Family: `qwen3_tts`, `runtime_status="unsupported"`, no quantized layers. The
separate `ComfyUI-Qwen3-TTS-Quant` loader needs its own `q3tts.metadata` layer
manifest and a config directory, which this quantizer does not write. Detection
(talker text/codec embeddings, `codec_head` and first-layer attention) names the
model and conversion is refused; use the pack's quantizer.
