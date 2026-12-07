# Zonos3 Mini Turbo (detection only)

Family: `zonos3`, `runtime_status="unsupported"`, no quantized layers. The
separate `ComfyUI-Zonos3-Mini-Turbo` engine reads raw tensors, quantizes only
its MoE expert banks with a per-row bank codec and requires its own
`int8_experts` metadata. Any dense layer written here would not load. Detection
(`block_attnres_queries`, `multi_output`, `speaker_projection`, router) names the
model and conversion is refused; use the pack's converter.
