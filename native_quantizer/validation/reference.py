"""Independent reference reconstruction used by validation."""

from __future__ import annotations

import math
import torch

from native_quantizer.codecs.widths import decode_width_runtime_weight, validate_width_tensors


def reference_hadamard(size: int) -> torch.Tensor:
    """INDEPENDENT regular-Hadamard construction for the validation-only
    reference decoders. Deliberately shares no code with build_hadamard:
    the point is that a bug in the production path cannot hide inside the
    validator. Slow, unnormalized-cached, fine for validation."""
    h4 = torch.tensor([[1, 1, 1, -1],
                       [1, 1, -1, 1],
                       [1, -1, 1, 1],
                       [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    current = 4
    while current < size:
        h = torch.kron(h, h4)
        current *= 4
    return h / math.sqrt(size)


def _reference_rotate(weight: torch.Tensor, convrot_groupsize: int) -> torch.Tensor:
    """W @ H^T per ConvRot group (plain matmul; no fast paths)."""
    h = reference_hadamard(convrot_groupsize).to(weight.device)
    n, k = weight.shape
    groups = k // convrot_groupsize
    return torch.matmul(weight.float().reshape(n, groups, convrot_groupsize),
                        h.T).reshape(n, k)


def reference_decode_w4a8(packed: torch.Tensor, s_rel: torch.Tensor,
                          s_channel: torch.Tensor, codebook: torch.Tensor,
                          group_size: int, convrot_groupsize: int,
                          output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Independent W4A8 decode from the format spec: even column = low nibble
    (unsigned 4-bit code), codebook lookup, per-group fp8 scale, rowwise
    fp32 channel scale, round to int8, inverse ConvRot. Validation only."""
    n, k_half = packed.shape
    k = k_half * 2
    groups = k // group_size
    p = packed.to(torch.int32) & 0xFF
    codes = torch.empty(n, k, dtype=torch.int32, device=packed.device)
    codes[:, 0::2] = p & 0xF
    codes[:, 1::2] = (p >> 4) & 0xF
    values = codebook.to(device=packed.device, dtype=torch.float32)[codes]
    values = values.view(n, groups, group_size) * s_rel.float().unsqueeze(-1)
    int8_weight = values.view(n, k).round().clamp_(-127, 127).to(torch.int8)
    weight_rotated = (int8_weight.float().view(n, groups, group_size)
                      * s_channel.float().view(n, 1, 1)).view(n, k)
    return _reference_rotate(weight_rotated, convrot_groupsize).to(output_dtype)


def reference_decode_w4a4(packed: torch.Tensor, scale: torch.Tensor,
                          convrot_groupsize: int,
                          output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Independent W4A4 decode: SIGNED nibbles ([-8, 7], low = even column),
    rowwise absmax/7 scale, inverse ConvRot. Validation only."""
    n, k_half = packed.shape
    k = k_half * 2
    p = packed.to(torch.int32) & 0xFF
    lo = p & 0xF
    hi = (p >> 4) & 0xF
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    codes = torch.empty(n, k, dtype=torch.float32, device=packed.device)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    w_rot = codes * scale.to(device=packed.device, dtype=torch.float32).reshape(-1, 1)
    return _reference_rotate(w_rot, convrot_groupsize).to(output_dtype)


def reference_decode_int8(q: torch.Tensor, scale: torch.Tensor,
                          output_dtype: torch.dtype = torch.float32, convrot_groupsize=None) -> torch.Tensor:
    """Independent rowwise INT8 decode: q.float() * scale [N, 1]. Validation
    only (matches the eager backend broadcast exactly)."""
    decoded = q.float() * scale.to(device=q.device, dtype=torch.float32).reshape(-1, 1)
    return (_reference_rotate(decoded, convrot_groupsize) if convrot_groupsize else decoded).to(output_dtype)


def reference_decode_width(tensors, fmt, group_size=16, convrot_groupsize=256):
    validate_width_tensors(tensors, fmt, group_size, convrot_groupsize)
    rotated = decode_width_runtime_weight(tensors, fmt, group_size).float() * tensors["_s_channel"].float()[:, None]
    return _reference_rotate(rotated, convrot_groupsize)


def _minifloat_table(exponent_bits: int, mantissa_bits: int, bias: int, ieee: bool) -> torch.Tensor:
    """Every value of a signed 8-bit float, built from its bit fields in Python.

    ``ieee`` formats (E5M2) reserve the top exponent for Inf and NaN. E4M3FN
    reserves only S.1111.111. No PyTorch FP8 conversion is involved."""
    values = []
    top = (1 << exponent_bits) - 1
    ones = (1 << mantissa_bits) - 1
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exponent = (byte >> mantissa_bits) & top
        mantissa = byte & ones
        if exponent == top and (ieee or mantissa == ones):
            magnitude = math.inf if ieee and mantissa == 0 else math.nan
        elif exponent == 0:
            magnitude = mantissa * 2.0 ** (1 - bias - mantissa_bits)
        else:
            magnitude = (1 + mantissa / (1 << mantissa_bits)) * 2.0 ** (exponent - bias)
        values.append(sign * magnitude)
    return torch.tensor(values, dtype=torch.float32)


def _reference_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.uint8).to(torch.int64)


def reference_decode_fp8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent FP8 decode: table lookup of the stored byte times one scale."""
    if q.dtype == torch.float8_e4m3fn:
        table = _minifloat_table(4, 3, 7, False)
    elif q.dtype == torch.float8_e5m2:
        table = _minifloat_table(5, 2, 15, True)
    else:
        raise TypeError(f"unsupported FP8 storage {q.dtype}")
    return table[_reference_bytes(q)] * scale.float().reshape(())


def _reference_block_scales(stored: torch.Tensor, r0: int, r1: int, blocks: int) -> torch.Tensor:
    """Row slice of a block-linear scale plane as raw bytes, one per logical block.

    Scales sit in 512-byte GOBs covering 128 rows by 4 block columns. Inside a
    GOB the byte order follows cuBLAS: rows modulo 32 step by 16 bytes, the
    remaining quarter of the row index by 4, then the block column."""
    rows = torch.arange(r0, r1).unsqueeze(1)
    cols = torch.arange(blocks).unsqueeze(0)
    gobs_per_row = (blocks + 3) // 4
    within = rows % 128
    index = (((rows // 128) * gobs_per_row + cols // 4) * 512
             + (within % 32) * 16 + (within // 32) * 4 + cols % 4)
    return _reference_bytes(stored).reshape(-1)[index]


def reference_decode_nvfp4(packed: torch.Tensor, block_scales: torch.Tensor,
                           tensor_scale: torch.Tensor, first_row: int = 0) -> torch.Tensor:
    """Independent NVFP4 decode of consecutive rows starting at ``first_row``.

    High nibble is the even column. Each E2M1 code is scaled by its 16-wide
    block's E4M3 scale and the tensor scale. ``block_scales`` is the whole
    stored plane because its rows are interleaved."""
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    n, half = packed.shape
    byte = _reference_bytes(packed)
    values = torch.stack((e2m1[byte >> 4], e2m1[byte & 0xF]), dim=-1).reshape(n, -1, 16)
    scales = _minifloat_table(4, 3, 7, False)[
        _reference_block_scales(block_scales, first_row, first_row + n, half // 8)]
    return (values * (scales * tensor_scale.float().reshape(())).unsqueeze(-1)).reshape(n, half * 2)


def reference_decode_mxfp8(q: torch.Tensor, block_scales: torch.Tensor,
                           first_row: int = 0) -> torch.Tensor:
    """Independent MXFP8 decode: E4M3 values times a power-of-two E8M0 scale per 32-wide block."""
    n, k = q.shape
    values = _minifloat_table(4, 3, 7, False)[_reference_bytes(q)].reshape(n, -1, 32)
    exponents = _reference_block_scales(block_scales, first_row, first_row + n, k // 32) - 127
    scales = torch.ldexp(torch.ones(exponents.shape), exponents.to(torch.int32))
    return (values * scales.unsqueeze(-1)).reshape(n, k)
