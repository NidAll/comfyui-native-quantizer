"""Packing, shape checks and reconstruction for Kitchen's 3, 5 and 6-bit INT8 layouts."""

from __future__ import annotations

import torch

from native_quantizer.codecs.rotation import build_hadamard, rotate_weight
from native_quantizer.dtypes import FLOAT_DTYPES
from native_quantizer.errors import PolicyError
from native_quantizer.formats import WIDTH_FORMATS

# Codes are split into a low plane followed by a high plane: (low, high) bits.
_PLANES = {3: (2, 1), 5: (4, 1), 6: (4, 2)}


def validate_width_shape(fmt: str, k: int, group_size: int, convrot_groupsize: int = 256):
    label = WIDTH_FORMATS[fmt].label
    if type(group_size) is not int or group_size <= 0 or group_size % 16:
        raise PolicyError(f"{label} group size must be a positive multiple of 16")
    if k <= 0 or k % group_size or k % 256 or convrot_groupsize != 256:
        raise PolicyError(f"{label} requires K divisible by 256 and group_size={group_size}, with ConvRot 256 (K={k})")


def width_weight_is_quantizable(fmt, shape, dtype, group_size, convrot_groupsize):
    if len(shape) != 2 or dtype not in FLOAT_DTYPES or shape[0] <= 0:
        return False, "requires a nonempty 2D float weight"
    try:
        validate_width_shape(fmt, int(shape[1]), group_size, convrot_groupsize)
    except PolicyError as exc:
        return False, str(exc)
    return True, ""


def _unpack_plane(plane: torch.Tensor, width: int, k: int) -> torch.Tensor:
    per_byte = 8 // width
    out = torch.empty((plane.shape[0], k), dtype=torch.int32, device=plane.device)
    for offset in range(per_byte):
        out[:, offset::per_byte] = (plane >> (width * offset)) & ((1 << width) - 1)
    return out


def _pack_plane(values: torch.Tensor, width: int) -> torch.Tensor:
    per_byte = 8 // width
    out = torch.zeros_like(values[:, 0::per_byte])
    for offset in range(per_byte):
        out |= values[:, offset::per_byte] << (width * offset)
    return out


def unpack_codes(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Independent low plane followed by high plane decoder, first column in the low bits."""
    if packed.ndim != 2 or packed.dtype != torch.int8 or packed.shape[1] <= 0 or packed.shape[1] * 8 % bits:
        raise PolicyError(f"{bits}-bit packed weight must be int8 [N, {bits}K/8] with integral K")
    low, high = _PLANES[bits]
    k = packed.shape[1] * 8 // bits
    raw = packed.to(torch.int32) & 255
    split = k * low // 8
    return _unpack_plane(raw[:, :split], low, k) | (_unpack_plane(raw[:, split:], high, k) << low)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    low, high = _PLANES[bits]
    align = 8 // high
    if (codes.ndim != 2 or codes.shape[1] % align or codes.dtype.is_floating_point
            or bool(((codes < 0) | (codes >= 1 << bits)).any())):
        raise PolicyError(f"{bits}-bit codes must be integral [N,K], K divisible by {align}, in [0,{(1 << bits) - 1}]")
    codes = codes.to(torch.int32)
    return torch.cat((_pack_plane(codes & ((1 << low) - 1), low),
                      _pack_plane(codes >> low, high)), dim=1).to(torch.int8)


def level_table(tensors, fmt: str) -> torch.Tensor:
    """Level for every code: the stored codebook, or uniform levels around mid-range."""
    if WIDTH_FORMATS[fmt].codebook:
        return tensors["_codebook"].float()
    bits = WIDTH_FORMATS[fmt].bits
    return torch.arange(1 << bits, device=tensors[""].device).float() - (1 << (bits - 1))


def validate_width_tensors(tensors, fmt: str, group_size, convrot_groupsize=256, source_shape=None):
    spec = WIDTH_FORMATS[fmt]
    if "_correction" in tensors or ("_codebook" in tensors) != bool(spec.codebook):
        raise PolicyError(f"{spec.label} {spec.codebook_rule}")
    if not {"", "_s_rel", "_s_channel"} <= tensors.keys():
        raise PolicyError(f"{spec.label} requires packed weight, FP8 group scales and FP32 channel scales")
    packed, rel, channel = (tensors[key] for key in ("", "_s_rel", "_s_channel"))
    if packed.ndim != 2 or packed.dtype != torch.int8 or packed.shape[1] * 8 % spec.bits:
        raise PolicyError(f"malformed {spec.label} packed width/dtype")
    n, width = packed.shape
    k = width * 8 // spec.bits
    validate_width_shape(fmt, k, group_size, convrot_groupsize)
    if n <= 0 or (source_shape is not None and tuple(source_shape) != (n, k)):
        raise PolicyError(f"{spec.label} source and packed dimensions differ")
    if tuple(rel.shape) != (n, k // group_size) or rel.dtype != torch.float8_e4m3fn:
        raise PolicyError(f"malformed {spec.label} FP8 group scales")
    if tuple(channel.shape) != (n,) or channel.dtype != torch.float32:
        raise PolicyError(f"malformed {spec.label} FP32 channel scales")
    if not bool(torch.isfinite(rel.float()).all() and torch.isfinite(channel).all()) or bool((rel.float() < 0).any() or (channel <= 0).any()):
        raise PolicyError(f"non-finite or invalid {spec.label} scales")
    if spec.codebook:
        validate_width_codebook(tensors["_codebook"], fmt)
    return n, k


def validate_width_codebook(codebook: torch.Tensor, fmt: str) -> None:
    spec = WIDTH_FORMATS[fmt]
    if tuple(codebook.shape) != (len(spec.codebook),) or codebook.dtype != torch.float32:
        raise PolicyError(f"malformed {spec.label} FP32 codebook")
    if not bool(torch.isfinite(codebook).all()) or bool((codebook.diff() <= 0).any()):
        raise PolicyError(f"{spec.label} codebook must be finite and ascending")


def decode_width_runtime_weight(tensors, fmt: str, group_size: int) -> torch.Tensor:
    """Rotated INT8 weight the runtime multiplies with, before channel scales."""
    codes = unpack_codes(tensors[""], WIDTH_FORMATS[fmt].bits)
    n, k = codes.shape
    values = level_table(tensors, fmt)[codes].reshape(n, k // group_size, group_size)
    values = values * tensors["_s_rel"].float().unsqueeze(-1)
    return values.reshape(n, k).round().clamp(-127, 127).to(torch.int8)


def dequantize_width_weight(tensors, fmt: str, group_size=16, convrot_groupsize=256):
    validate_width_tensors(tensors, fmt, group_size, convrot_groupsize)
    rotated = decode_width_runtime_weight(tensors, fmt, group_size).float() * tensors["_s_channel"].float()[:, None]
    h = build_hadamard(convrot_groupsize, device=rotated.device)
    return rotate_weight(rotated, h, convrot_groupsize)
