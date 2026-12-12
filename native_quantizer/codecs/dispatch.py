"""Format routing for tensor encoding and reconstruction."""

from __future__ import annotations

import torch
from typing import Dict

from native_quantizer.codecs.int8 import dequantize_int8_tensorwise_weight, quantize_int8_tensorwise_weight
from native_quantizer.codecs.w4a4 import dequantize_w4a4_weight, quantize_w4a4_weight
from native_quantizer.codecs.w4a8 import dequantize_w4a8_weight, quantize_w4a8_weight
from native_quantizer.codecs.widths import dequantize_width_weight, validate_width_shape, validate_width_tensors
from native_quantizer.codecs.rotation import rotate_int8_convrot_weight
from native_quantizer.errors import PolicyError
from native_quantizer.formats import WIDTH_FORMATS
from native_quantizer.identity import FORMAT_INT8, FORMAT_W4A4, FORMAT_W4A8
from native_quantizer.runtime.kitchen import require_width_api


def quantize_weight_by_format(weight: torch.Tensor, fmt: str, group_size: int,
                              convrot_groupsize: int,
                              seed: int = 0,
                              codebook_mode: str = "auto",
                              optimization=None, activations=None,
                              ) -> Dict[str, torch.Tensor]:
    """Quantize with the W4A8 layout; returns the per-layer output tensors
    keyed by suffix ('' for the packed weight, '_s_rel', '_s_channel',
    '_codebook', optional '_correction')."""
    if fmt == 'int8-convrot':
        rotate = lambda x: rotate_int8_convrot_weight(x, convrot_groupsize)
        q, scale = quantize_int8_tensorwise_weight(rotate(weight), optimization, activations, rotate)
        return {'': q, '_scale': scale}
    if fmt in WIDTH_FORMATS:
        spec = WIDTH_FORMATS[fmt]
        if weight.ndim != 2 or weight.shape[0] <= 0:
            raise PolicyError(f"{spec.label} requires a nonempty 2D weight")
        validate_width_shape(fmt, int(weight.shape[1]), group_size, convrot_groupsize)
        if not bool(torch.isfinite(weight.float()).all()):
            raise PolicyError("cannot quantize a weight containing NaN or Inf")
        layout = require_width_api(fmt)
        table = torch.tensor(spec.codebook, device=weight.device) if spec.codebook else None
        packed, params = layout.quantize(weight.float(), group_size=group_size,
            convrot_groupsize=convrot_groupsize, bits=spec.bits, symmetric=True,
            scale_dtype=torch.float8_e4m3fn, codebook=table is not None,
            codebook_tensor=table, scale_search=True)
        out = layout.state_dict_tensors(packed, params)
        if optimization is not None and optimization.enabled:
            from native_quantizer.codecs.optimization import optimize_grouped
            rotate = lambda x: rotate_int8_convrot_weight(x, convrot_groupsize)
            out = optimize_grouped(rotate(weight.float()), out, fmt, group_size,
                                   optimization, activations, rotate)
        validate_width_tensors(out, fmt, group_size, convrot_groupsize, weight.shape)
        return out
    if fmt == FORMAT_W4A8:
        packed, s_rel, s_ch, corr, cb = quantize_w4a8_weight(
            weight, group_size=group_size, convrot_groupsize=convrot_groupsize,
            symmetric=True, scale_dtype=torch.float8_e4m3fn, codebook=True,
            seed=seed, codebook_mode=codebook_mode)
        out = {"": packed, "_s_rel": s_rel, "_s_channel": s_ch, "_codebook": cb}
        if corr is not None:
            out["_correction"] = corr
        if optimization is not None and optimization.enabled:
            from native_quantizer.codecs.optimization import optimize_grouped
            rotate = lambda x: rotate_int8_convrot_weight(x, convrot_groupsize)
            out = optimize_grouped(rotate(weight), out, fmt, group_size,
                                   optimization, activations, rotate)
        return out
    if fmt == FORMAT_INT8:
        q, scale = quantize_int8_tensorwise_weight(weight, optimization, activations)
        return {"": q, "_scale": scale}
    if fmt == FORMAT_W4A4:
        packed, scale = quantize_w4a4_weight(weight, convrot_groupsize, optimization, activations)
        return {"": packed, "_scale": scale}
    raise PolicyError(f"unknown quantization format {fmt!r}")


def dequantize_weight_by_format(tensors: Dict[str, torch.Tensor], fmt: str,
                                group_size: int, convrot_groupsize: int,
                                output_dtype: torch.dtype) -> torch.Tensor:
    if fmt == 'int8-convrot':
        rotated = dequantize_int8_tensorwise_weight(tensors[''], tensors['_scale'], torch.float32)
        return rotate_int8_convrot_weight(rotated, convrot_groupsize).to(output_dtype)
    if fmt in WIDTH_FORMATS:
        return dequantize_width_weight(tensors, fmt, group_size, convrot_groupsize).to(output_dtype)
    if fmt == FORMAT_W4A8:
        return dequantize_w4a8_weight(
            tensors[""], tensors["_s_rel"], tensors["_s_channel"],
            codebook=tensors.get("_codebook"), correction=tensors.get("_correction"),
            group_size=group_size, convrot_groupsize=convrot_groupsize,
            output_dtype=output_dtype)
    if fmt == FORMAT_INT8:
        return dequantize_int8_tensorwise_weight(tensors[""], tensors["_scale"],
                                                 output_dtype)
    if fmt == FORMAT_W4A4:
        return dequantize_w4a4_weight(tensors[""], tensors["_scale"],
                                      convrot_groupsize, output_dtype)
    raise PolicyError(f"unknown quantization format {fmt!r}")
