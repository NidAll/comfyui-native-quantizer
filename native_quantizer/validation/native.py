"""Native payload, scale, metadata and stored-weight reconstruction checks."""

from __future__ import annotations

import json
import math
import numpy as np
import torch
from typing import Any, Dict, List, Mapping

from native_quantizer.architectures.policies import TEXT_TOKEN_EMBEDDING
from native_quantizer.checkpoint_io.reader import CheckpointReader, RawSafetensorsFile
from native_quantizer.errors import InputError, UsageError
from native_quantizer.optimization import read_optimization_metadata
from native_quantizer.files import sha256_safetensors_payload
from native_quantizer.formats import NATIVE_FORMATS
from native_quantizer.identity import FORMAT_INT8, FORMAT_W4A4, LAYER_CONF_KEY
from native_quantizer.metadata import read_quant_metadata
from native_quantizer.validation.contracts import representative_layers
from native_quantizer.validation.reference import (
    reference_decode_fp8,
    reference_decode_int8,
    reference_decode_mxfp8,
    reference_decode_nvfp4,
    reference_decode_w4a4,
)

# The reference decoders repeat the encoder's arithmetic by another route, on
# another device in the CUDA case. Rounding moves relL2 by far less than this;
# misplaced rows, blocks or scales move it by orders of magnitude more.
RECONSTRUCTION_ABS_TOLERANCE = 1e-4
RECONSTRUCTION_REL_TOLERANCE = 0.01

DECODE_BYTES_PER_ELEMENT = 96
MAX_DECODE_ELEMENTS = 1 << 22


def verify_native_output(path: str) -> Dict[str, Any]:
    errors: List[str] = []
    with RawSafetensorsFile(path) as raw:
        try:
            provenance = json.loads(raw.metadata['comfy_quantizer'])
            read_optimization_metadata(provenance.get('optimization'))
            layers = read_quant_metadata(path)['layers']
            if not isinstance(layers, dict):
                raise ValueError('layers must be an object')
            source_format = provenance.get('format')
            reference = provenance.get('reference_recipe')
            if reference is not None:
                if (not isinstance(reference, dict) or not isinstance(reference.get('layers'), dict)
                        or reference['layers'] != layers or source_format != 'int8-convrot'):
                    errors.append('reference recipe settings disagree with output layers')
            spec = NATIVE_FORMATS.get(source_format)
            if spec is None:
                errors.append(f'unknown native output format {source_format!r}')
            elif spec.algorithm is None and layers:
                errors.append(f'{source_format}: precision conversion has quantized layers')
            elif spec.algorithm is not None and not layers:
                errors.append(f'{source_format}: no quantized layers recorded')
            if sha256_safetensors_payload(path) != provenance.get('payload_sha256'):
                errors.append('payload hash mismatch')
            algorithms = {f.algorithm: f for f in NATIVE_FORMATS.values() if f.algorithm}
            for layer, conf in layers.items():
                if not isinstance(layer, str) or not layer or not isinstance(conf, dict):
                    errors.append('malformed layer metadata')
                    continue
                fmt = conf.get('format')
                if fmt not in algorithms:
                    errors.append(f'{layer}: unknown format {fmt}')
                    continue
                if spec is not None and fmt != spec.algorithm:
                    errors.append(f'{layer}: format {fmt} disagrees with {source_format}')
                # Token embeddings deliberately use plain INT8, including in
                # an INT8 ConvRot conversion, because lookup has no input
                # activation to rotate.
                token_embedding = bool(TEXT_TOKEN_EMBEDDING.search(layer + '.weight'))
                if (source_format == 'int8-convrot' and not token_embedding
                        and reference is None and conf.get('convrot') is not True):
                    errors.append(f'{layer}: missing INT8 ConvRot metadata')
                if source_format == 'int4-convrot' and conf.get('linear_dtype') != 'int4':
                    errors.append(f'{layer}: missing INT4 activation request')
                weight = layer + '.weight'
                dtype, shape, _, _ = raw.get(weight)
                expected = {FORMAT_INT8: torch.int8, FORMAT_W4A4: torch.int8,
                            'float8_e4m3fn': torch.float8_e4m3fn,
                            'float8_e5m2': torch.float8_e5m2,
                            'nvfp4': torch.uint8, 'mxfp8': torch.float8_e4m3fn}[fmt]
                if dtype != expected or len(shape) != 2:
                    errors.append(f'{layer}: invalid weight dtype/shape')
                logical_shape = provenance.get('layer_shapes', {}).get(layer)
                if not isinstance(logical_shape, list) or len(logical_shape) != 2 or not all(type(x) is int and x > 0 for x in logical_shape):
                    errors.append(f'{layer}: missing original dimensions')
                    continue
                n, k = logical_shape
                expected_shape = (n, k // 2) if fmt in (FORMAT_W4A4, 'nvfp4') else (n, k)
                if tuple(shape) != expected_shape:
                    errors.append(f'{layer}: storage dimensions disagree with original dimensions')
                if fmt == FORMAT_INT8 and ('convrot' in conf or 'convrot_groupsize' in conf):
                    group = conf.get('convrot_groupsize')
                    if (conf.get('convrot') is not True or type(group) is not int
                            or group not in (16, 64, 256) or k % group):
                        errors.append(f'{layer}: invalid INT8 ConvRot parameters')
                if fmt == FORMAT_W4A4:
                    group = conf.get('convrot_groupsize')
                    if group not in (16, 64, 256) or k % group or k % 64 or conf.get('quant_group_size') != 64 or conf.get('linear_dtype') not in ('int4', 'int8'):
                        errors.append(f'{layer}: invalid W4A4 execution parameters')
                scale = raw.read_tensor(weight + '_scale')
                if fmt in ('nvfp4', 'mxfp8'):
                    group = 16 if fmt == 'nvfp4' else 32
                    expected_scale_shape = (((n + 127) // 128) * 128, (((k // group) + 3) // 4) * 4)
                    if n % group or k % group or tuple(scale.shape) != expected_scale_shape:
                        errors.append(f'{layer}: invalid swizzled block-scale dimensions')
                    if fmt == 'nvfp4' and scale.dtype != torch.float8_e4m3fn:
                        errors.append(f'{layer}: NVFP4 needs E4M3 block scales')
                if fmt == 'mxfp8':
                    if scale.dtype != torch.uint8 or bool((scale == 255).any()):
                        errors.append(f'{layer}: invalid E8M0 scales')
                else:
                    sf = scale.float()
                    if not bool(torch.isfinite(sf).all()) or bool((sf < 0).any()):
                        errors.append(f'{layer}: invalid scales')
                    if fmt != 'nvfp4' and bool((sf == 0).any()):
                        errors.append(f'{layer}: zero scales')
                if fmt in ('float8_e4m3fn', 'float8_e5m2') and (scale.dtype != torch.float32 or scale.numel() != 1):
                    errors.append(f'{layer}: FP8 needs one FP32 tensor scale')
                if fmt == FORMAT_INT8 and (scale.dtype != torch.float32 or tuple(scale.shape) != (shape[0], 1)):
                    errors.append(f'{layer}: INT8 needs FP32 [N,1] scales')
                if fmt == FORMAT_W4A4 and (scale.dtype != torch.float32 or tuple(scale.shape) != (shape[0],)):
                    errors.append(f'{layer}: W4A4 needs FP32 [N] scales')
                if fmt == 'nvfp4':
                    global_scale = raw.read_tensor(weight + '_scale_2').float()
                    if global_scale.numel() != 1 or not bool(torch.isfinite(global_scale).all()) or not bool((global_scale > 0).all()):
                        errors.append(f'{layer}: invalid NVFP4 tensor scale')
        except (KeyError, ValueError, TypeError, AttributeError, InputError, UsageError) as exc:
            errors.append(str(exc))
    return {'ok': not errors, 'errors': errors, 'runtime_verified': False}


def verify_native_reconstruction(path: str, reader: CheckpointReader, passthrough: Mapping[str, torch.dtype],
                                 metrics: Mapping[str, Mapping[str, Any]], *, full: bool, seed: int,
                                 max_memory: int) -> Dict[str, Any]:
    """Decode the written candidate and compare it with the source checkpoint.

    The encoder measures quality from tensors still in memory. This reads the
    file instead, using decoders that share no code with the encoders, so a
    payload written in the wrong order cannot be published with a good score.
    ``full`` covers every quantized layer and compares all other tensor bytes;
    otherwise the 16 largest layers and 8 seeded picks are decoded.
    ``passthrough`` maps each unquantized tensor to its expected output dtype."""
    errors: List[str] = []
    info = reader.info
    worst = {'layer': None, 'relative_l2': 0.0}
    compared = 0
    with RawSafetensorsFile(path) as raw:
        layers = read_quant_metadata(path)['layers']
        errors += _inventory_errors(raw, info, layers, passthrough)
        chosen = list(layers) if full else representative_layers(
            list(layers), lambda layer: info.by_name(layer + '.weight').nbytes, seed)
        if not errors:
            for layer in chosen:
                recorded = (metrics.get(layer + '.weight') or {}).get('relative_l2')
                stored = _stored_relative_l2(raw, reader, layer + '.weight', layers[layer], max_memory)
                if stored > worst['relative_l2']:
                    worst = {'layer': layer, 'relative_l2': stored}
                if recorded is None or not math.isfinite(stored) or abs(stored - recorded) > max(
                        RECONSTRUCTION_ABS_TOLERANCE, RECONSTRUCTION_REL_TOLERANCE * recorded):
                    errors.append(f'{layer}: stored weights decode to relL2 {stored:.6g}, '
                                  f'but the encoder measured {recorded if recorded is None else format(recorded, ".6g")}')
            if full:
                for name, dtype in passthrough.items():
                    compared += 1
                    if not _same_tensor(raw, reader, name, dtype, max_memory):
                        errors.append(f'{name}: stored values differ from the source tensor')
    return {'ok': not errors, 'errors': errors, 'mode': 'full' if full else 'representative',
            'decoded_layers': len(chosen), 'quantized_layers': len(layers),
            'compared_passthrough_tensors': compared, 'worst': worst}


def _inventory_errors(raw: RawSafetensorsFile, info: Any, layers: Mapping[str, Any],
                      passthrough: Mapping[str, torch.dtype]) -> List[str]:
    errors = []
    expected = set(passthrough)
    for name, dtype in passthrough.items():
        entry = raw.entries.get(name)
        if entry is None or entry[0] != dtype or tuple(entry[1]) != tuple(info.by_name(name).shape):
            errors.append(f'{name}: missing from the output, or stored with another dtype or shape')
    for layer, conf in layers.items():
        weight = layer + '.weight'
        if info.by_name(weight) is None:
            errors.append(f'{layer}: quantized layer has no source weight')
        expected |= {weight, weight + '_scale', f'{layer}.{LAYER_CONF_KEY}'}
        if conf['format'] == 'nvfp4':
            expected.add(weight + '_scale_2')
    extra = sorted(set(raw.entries) - expected)
    absent = [m.name for m in info.tensors if m.name not in raw.entries]
    if extra:
        errors.append(f'unexpected output tensors: {extra[:5]}')
    if absent:
        errors.append(f'source tensors missing from the output: {absent[:5]}')
    return errors


def _stored_relative_l2(raw: RawSafetensorsFile, reader: CheckpointReader, name: str,
                        conf: Mapping[str, Any], max_memory: int) -> float:
    source = reader.read_tensor(name)
    stored, scale = raw.read_tensor(name), raw.read_tensor(name + '_scale')
    tensor_scale = raw.read_tensor(name + '_scale_2') if conf['format'] == 'nvfp4' else None
    n, k = source.shape
    rows = max(1, min(MAX_DECODE_ELEMENTS, max_memory // DECODE_BYTES_PER_ELEMENT) // max(k, 1))
    error_sum = weight_sum = 0.0
    for r0 in range(0, n, rows):
        part = slice(r0, min(n, r0 + rows))
        decoded = _reference_decode(stored[part], scale, tensor_scale, conf, part)
        original = source[part].float()
        weight_sum += original.double().square().sum().item()
        error_sum += (original - decoded).double().square().sum().item()
    return math.sqrt(error_sum / max(weight_sum, 1e-300))


def _reference_decode(stored: torch.Tensor, scale: torch.Tensor, tensor_scale: Any,
                      conf: Mapping[str, Any], part: slice) -> torch.Tensor:
    fmt = conf['format']
    if fmt == FORMAT_INT8:
        return reference_decode_int8(stored, scale[part],
                                     convrot_groupsize=conf.get('convrot_groupsize') if conf.get('convrot') else None)
    if fmt == FORMAT_W4A4:
        return reference_decode_w4a4(stored, scale[part], conf['convrot_groupsize'])
    if fmt == 'nvfp4':
        return reference_decode_nvfp4(stored, scale, tensor_scale, part.start)
    if fmt == 'mxfp8':
        return reference_decode_mxfp8(stored, scale, part.start)
    return reference_decode_fp8(stored, scale)


def _same_tensor(raw: RawSafetensorsFile, reader: CheckpointReader, name: str,
                 dtype: torch.dtype, max_memory: int) -> bool:
    if reader.info.by_name(name).dtype == dtype:
        stored, source = raw.read_bytes(name), reader.read_bytes(name)
        step = 1 << 24
        return len(stored) == len(source) and all(
            np.array_equal(np.frombuffer(stored[at:at + step], np.uint8), np.frombuffer(source[at:at + step], np.uint8))
            for at in range(0, len(stored), step))
    stored, source = raw.read_tensor(name).reshape(-1), reader.read_tensor(name).reshape(-1)
    step = max(1, min(MAX_DECODE_ELEMENTS, max_memory // DECODE_BYTES_PER_ELEMENT))
    return all(torch.equal(stored[at:at + step].view(torch.uint8), source[at:at + step].to(dtype).view(torch.uint8))
               for at in range(0, source.numel(), step))
