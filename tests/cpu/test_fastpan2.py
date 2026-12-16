"""FastPAN2: routing, the official INT8 selection and protected tensors.

FastPAN2 is ComfyUI's PAN2 class built with ``gate_compress`` (a square VSA gate
in every joint block) and PDD output heads declared in the "config" metadata.
The layer set comes from the header of the official Comfy-Org file
``fastpan2_int8_convrot.safetensors``: 13 INT8 linears in each of the 44 joint
blocks (572), with the context refiner, embedders, modulation and the output
head left in BF16/F32. Only shapes and tiny synthetic tensors are used here, so
nothing measures image quality, speed or memory.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from native_quantizer import api
from native_quantizer.architectures.detection import detect_architecture
from native_quantizer.architectures.policies import get_family
from native_quantizer.errors import UnknownArchitectureError
from native_quantizer.identity import FORMAT_INT8, FORMAT_MIXED
from native_quantizer.metadata import read_quant_metadata
from native_quantizer.options import ConversionOptions
from native_quantizer.planning.classification import classify_tensors
from native_quantizer.planning.types import DecisionKind
from native_quantizer.testing.self_tests import _ckpt
from tests.cpu.test_architecture_detection import headers
from tests.support import isolated_module as setUpModule, load_comfy_cpu

DIT = 'model.diffusion_model.'
GATE = 'transformer_blocks.0.attn.to_gate_compress.weight'
ATTN = ('to_q', 'to_k', 'to_v', 'add_q_proj', 'add_k_proj', 'add_v_proj', 'to_out.0', 'to_add_out',
        'to_gate_compress')
FFN = ('ff.net.0.proj', 'ff.net.2', 'ff_context.net.0.proj', 'ff_context.net.2')
CONVROT = {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}


def official_layers(blocks=44):
    """The INT8 layers of the official FastPAN2 file, 13 per joint block."""
    return {f'transformer_blocks.{b}.{name}' for b in range(blocks)
            for name in tuple(f'attn.{n}' for n in ATTN) + FFN}


def pan2_shapes(dim=4096, layers=44, refiners=4, gate=True, heads=32, curves=True):
    """Tensor shapes of ComfyUI's PAN2 module (comfy/ldm/pan2/model.py)."""
    head_dim, adaln = 128, 192 if curves else dim
    shapes = {
        'x_embedder.weight': (dim, 97, 1, 2, 2), 'x_embedder.bias': (dim,),
        'context_embedder.0.weight': (dim,), 'context_embedder.1.weight': (dim, dim),
        'context_embedder.1.bias': (dim,), 'context_type_embedding': (dim,),
        'norm_out.linear.weight': (2 * dim, adaln), 'norm_out.linear.bias': (2 * dim,),
        'proj_out.weight': (heads * 192, dim), 'proj_out.bias': (heads * 192,),
    }
    if curves:
        shapes['adaln_t_table'] = (4097, 192)
    else:
        shapes.update({'time_embedder.linear_1.weight': (dim, 256), 'time_embedder.linear_1.bias': (dim,),
                       'time_embedder.linear_2.weight': (dim, dim), 'time_embedder.linear_2.bias': (dim,)})
    for r in range(refiners):
        p = f'context_refiner.{r}.'
        shapes.update({p + 'norm1.weight': (dim,), p + 'norm2.weight': (dim,),
                       p + 'attn.norm_q.weight': (head_dim,), p + 'attn.norm_k.weight': (head_dim,),
                       p + 'ff.net.0.proj.weight': (8 * dim, dim), p + 'ff.net.2.weight': (dim, 4 * dim)})
        shapes.update({p + f'attn.{n}.weight': (dim, dim) for n in ('to_q', 'to_k', 'to_v', 'to_out.0')})
    for b in range(layers):
        p = f'transformer_blocks.{b}.'
        shapes.update({p + 'norm1.linear.weight': (6 * dim, adaln), p + 'norm1.linear.bias': (6 * dim,),
                       p + 'scale_shift_table_context': (6 * dim,)})
        for name, hidden in (('ff', 8 * dim), ('ff_context', 4 * dim)):
            shapes.update({p + f'{name}.net.0.proj.weight': (hidden, dim), p + f'{name}.net.0.proj.bias': (hidden,),
                           p + f'{name}.net.2.weight': (dim, hidden), p + f'{name}.net.2.bias': (dim,)})
        shapes.update({p + f'attn.{n}.weight': (head_dim,)
                       for n in ('norm_q', 'norm_k', 'norm_added_q', 'norm_added_k')})
        for n in ATTN[:-1]:
            shapes.update({p + f'attn.{n}.weight': (dim, dim), p + f'attn.{n}.bias': (dim,)})
        if gate:
            shapes[p + 'attn.to_gate_compress.weight'] = (dim, dim)
    return shapes


def decisions(shapes, native_algorithm=None):
    info = _ckpt(list(shapes.items()))
    detection = detect_architecture(info)
    return detection, {d.name: d.kind for d in classify_tensors(
        info, detection, FORMAT_MIXED, None, [], [], [], None, None, native_algorithm=native_algorithm)}


def quantized(kinds):
    return {name.removesuffix('.weight') for name, kind in kinds.items() if kind == DecisionKind.QUANTIZE}


def small_state(seed=0):
    """One joint block and one refiner block at width 256, ConvRot-compatible."""
    g = torch.Generator().manual_seed(seed)
    return {name: (torch.ones(shape) if 'norm' in name and 'linear' not in name
                   else torch.randn(shape, generator=g) * .05)
            for name, shape in pan2_shapes(dim=256, layers=1, refiners=1, heads=2).items()}


PDD_CONFIG = json.dumps({'transformer': {'pdd_sigmas': [1.0, 0.5, 0.0]}})


class FastPan2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def convert(self, state, name='output', **options):
        source, output = self.root / 'source.safetensors', self.root / f'{name}.safetensors'
        save_file(state, str(source), metadata={'format': 'pt', 'config': PDD_CONFIG})
        request = dict(model=str(source), output=str(output), format='int8-convrot', device='cpu',
                       target_runtime='cpu', max_memory='16M', validate=True, progress='off', log_level='error')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(api.convert(ConversionOptions(**{**request, **options})), 0)
        self.assertTrue(api.verify_output(str(output))['ok'])
        layers = read_quant_metadata(str(output))['layers']
        with safe_open(str(output), framework='pt') as st:
            result = {key: st.get_tensor(key) for key in st.keys()}
            metadata = st.metadata()
        for key, value in state.items():
            if key.removesuffix('.weight') not in layers:
                self.assertEqual(result[key].dtype, value.dtype, key)
                self.assertTrue(torch.equal(result[key], value), key)
        return layers, result, metadata

    def test_bare_and_prefixed_names_select_the_official_layers(self):
        for prefix in ('', DIT):
            for curves in (True, False):
                shapes = {prefix + k: v for k, v in pan2_shapes(curves=curves).items()}
                for algorithm in (None, FORMAT_INT8):
                    with self.subTest(prefix=prefix, curves=curves, algorithm=algorithm):
                        detection, kinds = decisions(shapes, algorithm)
                        self.assertEqual(detection.architecture, 'fastpan2')
                        self.assertEqual(detection.confidence, 'high')
                        selected = {k[len(prefix):] for k in quantized(kinds)}
                        self.assertEqual(selected, official_layers())
                        self.assertEqual(len(selected), 572)

    def test_protected_tensors_stay_at_source_precision(self):
        _, kinds = decisions(pan2_shapes())
        for name in ('context_refiner.0.attn.to_q.weight', 'context_refiner.3.attn.to_out.0.weight',
                     'context_refiner.0.ff.net.0.proj.weight', 'context_refiner.0.ff.net.2.weight',
                     'x_embedder.weight', 'context_embedder.1.weight', 'context_type_embedding',
                     'transformer_blocks.0.norm1.linear.weight', 'transformer_blocks.43.scale_shift_table_context',
                     'transformer_blocks.0.attn.norm_added_q.weight', 'norm_out.linear.weight',
                     'proj_out.weight', 'adaln_t_table'):
            with self.subTest(name=name):
                self.assertNotEqual(kinds[name], DecisionKind.QUANTIZE)

    def test_nearest_families_are_unchanged(self):
        # Plain PAN 2 has no gate; like the official PAN 2 INT8 file, it also keeps the refiner.
        detection, kinds = decisions(pan2_shapes(gate=False, heads=1, curves=False))
        self.assertEqual(detection.architecture, 'pan2')
        self.assertNotIn('transformer_blocks.0.attn.to_gate_compress', quantized(kinds))
        self.assertNotEqual(kinds['context_refiner.0.attn.to_q.weight'], DecisionKind.QUANTIZE)
        self.assertEqual(len(quantized(kinds)), 44 * 12)
        for family in ('pan2', 'lens', 'fastpan2'):
            with self.subTest(family=family):
                self.assertEqual(detect_architecture(_ckpt(list(headers()[family].items()))).architecture, family)
        self.assertEqual(get_family('PAN2').family, 'pan2')
        self.assertEqual(get_family('FastPAN2').family, 'fastpan2')

    def test_incomplete_or_malformed_signatures_do_not_route_here(self):
        fixture = headers()['fastpan2']
        optional = {'transformer_blocks.0.attn.norm_added_q.weight', 'context_refiner.0.attn.to_q.weight'}
        for missing in set(fixture) - optional:
            incomplete = {k: v for k, v in fixture.items() if k != missing}
            with self.subTest(missing=missing):
                try:
                    detected = detect_architecture(_ckpt(list(incomplete.items()))).architecture
                except UnknownArchitectureError:
                    continue
                self.assertNotEqual(detected, 'fastpan2')
        # A gate ComfyUI cannot load must not fall back to PAN 2 or to Lens.
        for shape in ((256, 255), (512, 256), (256,)):
            with self.subTest(gate=shape), self.assertRaises(UnknownArchitectureError):
                detect_architecture(_ckpt(list(dict(fixture, **{GATE: shape}).items())))

    def test_synthetic_conversion_validates_and_keeps_the_pdd_config(self):
        state = small_state()
        layers, result, metadata = self.convert(state)
        self.assertEqual(layers, dict.fromkeys(official_layers(1), CONVROT))
        # ComfyUI sizes the PDD output head from this metadata; losing it breaks loading.
        self.assertEqual(metadata['config'], PDD_CONFIG)
        for layer in layers:
            self.assertEqual(result[layer + '.weight'].dtype, torch.int8, layer)

    def test_comfy_model_selects_the_official_layers(self):
        ops, _ = load_comfy_cpu()
        from comfy.ldm.pan2.model import PAN2
        sigmas = torch.linspace(1, 0, 33).tolist()
        model = PAN2(adaln_curve_grid=4097, adaln_curve_dim=192, gate_compress=True, pdd_sigmas=sigmas,
                     device='meta', dtype=torch.bfloat16, operations=ops.disable_weight_init)
        shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        self.assertEqual(shapes, pan2_shapes())
        detection, kinds = decisions(shapes, FORMAT_INT8)
        self.assertEqual(detection.architecture, 'fastpan2')
        self.assertEqual(quantized(kinds), official_layers())

    def test_converted_layers_load_and_run_in_comfy(self):
        ops, utils = load_comfy_cpu()
        from comfy import model_detection
        from comfy.ldm.pan2.model import PAN2
        state = small_state(1)
        _, result, metadata = self.convert(state)
        config = model_detection.detect_unet_config(result, '', metadata=metadata)
        self.assertTrue(config['gate_compress'])
        self.assertEqual(config['pdd_sigmas'], [1.0, 0.5, 0.0])
        result, _ = utils.convert_old_quants(result, metadata=metadata)
        options = dict(dim=256, num_heads=2, num_layers=1, num_refiner_layers=1, text_dim=256,
                       adaln_curve_grid=4097, adaln_curve_dim=192, gate_compress=True,
                       pdd_sigmas=[1.0, 0.5, 0.0], dtype=torch.float32, device='cpu')
        base = PAN2(**options, operations=ops.disable_weight_init)
        base.load_state_dict(state, strict=True)
        native = PAN2(**options, operations=ops.mixed_precision_ops(compute_dtype=torch.float32))
        native.load_state_dict(result, strict=True)
        g = torch.Generator().manual_seed(2)
        for name in sorted(official_layers(1)):
            with self.subTest(layer=name), torch.inference_mode():
                x = torch.randn(1, 8, base.get_submodule(name).weight.shape[1], generator=g)
                expected = base.get_submodule(name)(x)
                actual = native.get_submodule(name)(x)
                self.assertLess(float((actual - expected).norm() / expected.norm()), .05)


if __name__ == '__main__':
    unittest.main()
