"""Serialized Kitchen width layouts (3, 5 and 6-bit) and provenance contracts."""

from __future__ import annotations

import random
import torch

from native_quantizer.codecs.widths import validate_width_codebook, validate_width_shape
from native_quantizer.dtypes import TORCH_TO_SAFE
from native_quantizer.errors import PolicyError
from native_quantizer.formats import WIDTH_FORMATS
from native_quantizer.identity import FORMAT_MIXED, format_revision


def representative_layers(layers, size_of, seed):
    """Layers decoded when full validation was not requested: 16 largest plus 8 seeded picks."""
    ordered = sorted(layers, key=size_of, reverse=True)
    picks = (random.Random(seed or 0).sample(ordered, min(8, len(ordered)))  # noqa: S311
             if len(ordered) > 16 else [])
    return list({id(layer): layer for layer in ordered[:16] + picks}.values())


def width_checkpoint_contract(st, layer, conf, source_shape=None):
    fmt = conf["format"]
    spec = WIDTH_FORMATS[fmt]
    if conf.get("convrot") is not True:
        raise PolicyError(f"{spec.label} metadata requires convrot=true")
    gs, cgs = conf.get("group_size"), conf.get("convrot_groupsize")
    names = set(st.keys())
    base = layer + ".weight"
    required = {base, base + "_s_rel", base + "_s_channel"}
    if not required <= names:
        raise PolicyError(f"{spec.label} requires scales")
    if base + "_correction" in names or (base + "_codebook" in names) != bool(spec.codebook):
        raise PolicyError(f"{spec.label} {spec.codebook_rule}")
    weight = st.get_slice(base)
    shape = tuple(weight.get_shape())
    if len(shape) != 2 or weight.get_dtype() != "I8" or shape[1] * 8 % spec.bits:
        raise PolicyError(f"malformed {spec.label} packed width/dtype")
    n, width = shape
    k = width * 8 // spec.bits
    validate_width_shape(fmt, k, gs, cgs)
    if n <= 0 or source_shape is not None and tuple(source_shape) != (n, k):
        raise PolicyError(f"{spec.label} source and packed dimensions differ")
    rel, channel = st.get_slice(base + "_s_rel"), st.get_slice(base + "_s_channel")
    if tuple(rel.get_shape()) != (n, k // gs) or rel.get_dtype() != TORCH_TO_SAFE[torch.float8_e4m3fn]:
        raise PolicyError(f"malformed {spec.label} FP8 group scales")
    if tuple(channel.get_shape()) != (n,) or channel.get_dtype() != "F32":
        raise PolicyError(f"malformed {spec.label} FP32 channel scales")
    rows = max(1, min(1024, (8 * 1024**2) // (8 * (k // gs) + 16)))
    for r0 in range(0, n, rows):
        sr, sc = rel[r0:r0+rows].float(), channel[r0:r0+rows]
        if not bool(torch.isfinite(sr).all() and torch.isfinite(sc).all()) or bool((sr < 0).any() or (sc <= 0).any()):
            raise PolicyError(f"non-finite or invalid {spec.label} scales")
    if spec.codebook:
        validate_width_codebook(st.get_tensor(base + "_codebook"), fmt)
    return n, k


def width_extension_contract(fmt, extension, groups):
    """Validate namespaced provenance without importing a runtime decoder."""
    if not isinstance(extension, dict):
        return False
    mode = extension.get("format")
    quant = extension.get("quantization")
    if not isinstance(quant, dict):
        return False
    formats = quant.get("formats", {})
    contract = formats.get(fmt, {}) if mode == FORMAT_MIXED and isinstance(formats, dict) else quant
    if not isinstance(contract, dict):
        return False
    return (mode in (fmt, FORMAT_MIXED)
        and extension.get("format_revision") == format_revision(mode)
        and extension.get("schema") == ("comfy_wxa8/v2" if mode == FORMAT_MIXED else "comfy_wxa8/v1")
        and contract.get("weight_bits") == WIDTH_FORMATS[fmt].bits and contract.get("activation_bits") == 8
        and contract.get("packing") == WIDTH_FORMATS[fmt].packing
        and contract.get("scale_dtype") == "fp8_e4m3fn"
        and contract.get("convrot") is True and contract.get("convrot_groupsize") == 256
        and groups == {contract.get("group_size")})
