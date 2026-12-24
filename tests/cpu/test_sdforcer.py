"""SDForcer: routing, the official INT8 selection and a native forward on synthetic tensors.

SDForcer is ComfyUI's Trellis2 class with an ``ml_adapter`` on the three sparse flow
models. The layer set follows the official ``sdforcer_int8_convrot.safetensors``: eight
linears in each of the 30 blocks of four flow models, minus the 2050-wide image
projections of ``img2shape_512`` (930). No real weight is used, so nothing here
measures mesh quality, speed or memory.
"""
import contextlib
import io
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

CONVROT = {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}
SPARSE = ('img2shape', 'img2shape_512', 'shape2txt')
FLOWS = (*SPARSE, 'structure_model')
PROJECTION = 'cross_attn.proj_linear'
LINEARS = ('self_attn.to_qkv', 'self_attn.to_out', 'cross_attn.cross_attn_block.to_q',
           'cross_attn.cross_attn_block.to_kv', 'cross_attn.cross_attn_block.to_out',
           'mlp.mlp.0', 'mlp.mlp.2')


def official_layers(blocks=30, flows=FLOWS):
    layers = {f'{flow}.blocks.{b}.{name}' for flow in flows for b in range(blocks) for name in LINEARS}
    return layers | {f'{flow}.blocks.{b}.{PROJECTION}' for flow in flows if flow != 'img2shape_512'
                     for b in range(blocks)}


def full_layout(blocks=30, width=1536, cond=1024, hidden=8192, projection=2048, heads=12, adapter=True,
                image_projection=True):
    """Every tensor of ComfyUI's Trellis2 module, written out without importing ComfyUI."""
    shapes = {}

    def linear(name, rows, columns):
        shapes.update({f'{name}.weight': (rows, columns), f'{name}.bias': (rows,)})

    for flow in FLOWS:
        sparse = flow in SPARSE
        channels = 32 if sparse else 8
        linear(f'{flow}.t_embedder.mlp.0', width, 256)
        linear(f'{flow}.t_embedder.mlp.2', width, width)
        linear(f'{flow}.adaLN_modulation.1', 6 * width, width)
        linear(f'{flow}.input_layer', width, (98 if adapter else 64) if flow == 'shape2txt' else channels)
        linear(f'{flow}.out_layer', channels, width)
        if adapter and sparse:
            linear(f'{flow}.ml_adapter', cond, 3088)
        columns = projection + 2 * (adapter and flow == 'img2shape_512') if sparse else cond
        for b in range(blocks):
            block = f'{flow}.blocks.{b}'
            cross = f'{block}.cross_attn' + ('.cross_attn_block' if image_projection else '')
            linear(f'{block}.self_attn.to_qkv', 3 * width, width)
            linear(f'{block}.self_attn.to_out', width, width)
            linear(f'{cross}.to_q', width, width)
            linear(f'{cross}.to_kv', 2 * width, cond)
            linear(f'{cross}.to_out', width, width)
            if image_projection:
                linear(f'{block}.{PROJECTION}', width, columns)
            linear(f'{block}.mlp.mlp.0', hidden, width)
            linear(f'{block}.mlp.mlp.2', width, hidden)
            shapes.update({f'{block}.norm2.weight': (width,), f'{block}.norm2.bias': (width,),
                           f'{block}.modulation': (6 * width,)})
            for attention in (f'{block}.self_attn', cross):
                shapes.update({f'{attention}.{k}_rms_norm.gamma': (heads, width // heads) for k in 'qk'})
    return shapes


SMALL = dict(blocks=1, width=256, cond=256, hidden=1024, projection=512, heads=4)


def small_state(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: (torch.ones(shape) if 'norm' in name and not name.endswith('bias')
                   else torch.randn(shape, generator=g) * .05) for name, shape in full_layout(**SMALL).items()}


def selected(shapes, native_algorithm=None):
    info = _ckpt(list(shapes.items()))
    detection = detect_architecture(info)
    return detection, {d.name.removesuffix('.weight') for d in classify_tensors(
        info, detection, FORMAT_MIXED, None, [], [], [], None, None,
        native_algorithm=native_algorithm) if d.kind == DecisionKind.QUANTIZE}


class SDForcerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def convert(self, state, fmt='int8-convrot', prefix=''):
        source, output = self.root / 'source.safetensors', self.root / f'{prefix}{fmt}.safetensors'
        state = {prefix + k: v for k, v in state.items()}
        save_file(state, str(source), metadata={'format': 'pt'})
        options = ConversionOptions(model=str(source), output=str(output), format=fmt, device='cpu',
                                    target_runtime='cpu', max_memory='32M', validate=True,
                                    progress='off', log_level='error')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(api.convert(options), 0)
        self.assertTrue(api.verify_output(str(output))['ok'])
        layers = read_quant_metadata(str(output))['layers']
        with safe_open(str(output), framework='pt') as st:
            result, metadata = {k: st.get_tensor(k) for k in st.keys()}, st.metadata()
        for key, value in state.items():
            if key.removesuffix('.weight') not in layers:
                self.assertEqual(result[key].dtype, value.dtype, key)
                self.assertTrue(torch.equal(result[key], value), key)
        return layers, result, metadata

    def test_bare_and_prefixed_names_select_the_official_layers(self):
        # The official file itself uses the ``model.`` prefix.
        for prefix in ('', 'model.', 'model.diffusion_model.'):
            shapes = {prefix + k: v for k, v in full_layout().items()}
            for algorithm in (None, FORMAT_INT8):
                with self.subTest(prefix=prefix, algorithm=algorithm):
                    detection, layers = selected(shapes, algorithm)
                    self.assertEqual(detection.architecture, 'sdforcer')
                    self.assertEqual(detection.confidence, 'high')
                    self.assertEqual(layers, {prefix + k for k in official_layers()})
                    self.assertEqual(len(layers), 930)

    def test_protected_tensors_stay_at_source_precision(self):
        _, layers = selected(full_layout(), FORMAT_INT8)
        for flow in FLOWS:
            for name in ('t_embedder.mlp.0', 't_embedder.mlp.2', 'adaLN_modulation.1', 'input_layer',
                         'out_layer', 'ml_adapter', 'blocks.0.norm2', 'blocks.0.modulation'):
                self.assertNotIn(f'{flow}.{name}', layers)
        for b in range(30):
            self.assertNotIn(f'img2shape_512.blocks.{b}.{PROJECTION}', layers)

    def test_plain_trellis2_and_pixal3d_are_unchanged(self):
        for name, projection in (('Trellis2', False), ('Pixal3D', True)):
            with self.subTest(model=name):
                detection, layers = selected(full_layout(adapter=False, image_projection=projection), FORMAT_INT8)
                self.assertEqual(detection.architecture, 'trellis2')
                self.assertEqual(len(layers), 840)
                self.assertFalse([k for k in layers if 'proj_linear' in k])
        self.assertEqual(get_family('Trellis2').family, 'trellis2')
        self.assertEqual(get_family('SDForcer').family, 'sdforcer')

    def test_texture_or_shape_models_alone(self):
        # ComfyUI also loads a file holding only the texture model, or only the shape and structure models.
        for flows in (('shape2txt',), ('img2shape', 'img2shape_512', 'structure_model')):
            with self.subTest(flows=flows):
                detection, layers = selected({k: v for k, v in full_layout().items() if k.split('.')[0] in flows})
                self.assertEqual(detection.architecture, 'sdforcer')
                self.assertEqual(set(detection.classifier_info['submodels']), set(flows))
                self.assertEqual(layers, official_layers(flows=flows))

    def test_incomplete_or_malformed_files_refuse(self):
        fixture = headers()['sdforcer']
        broken = [{k: v for k, v in fixture.items() if k != missing} for missing in fixture]
        broken += [{k: v for k, v in fixture.items() if not k.startswith(flow + '.')}
                   for flow in ('img2shape', 'img2shape_512', 'structure_model')]
        broken += [dict(fixture, **{name: shape}) for name, shape in (
            ('img2shape.ml_adapter.weight', (1024, 3072)), ('shape2txt.ml_adapter.weight', (1536, 3088)),
            ('img2shape_512.blocks.0.cross_attn.proj_linear.weight', (1536, 2048)),
            ('shape2txt.input_layer.weight', (1536, 64)),
            ('structure_model.blocks.0.self_attn.to_qkv.weight', (1536, 1536)))]
        for tensors in broken:
            with self.subTest(changed=sorted(set(fixture.items()) - set(tensors.items()))), \
                    self.assertRaises(UnknownArchitectureError):
                detect_architecture(_ckpt(list(tensors.items())))
        with self.assertRaises(UnknownArchitectureError):  # the adapter alone
            detect_architecture(_ckpt([('img2shape.ml_adapter.weight', (1024, 3088))]))

    def test_synthetic_conversion_validates_and_keeps_protected_tensors(self):
        state = small_state()
        for prefix in ('', 'model.'):
            with self.subTest(prefix=prefix):
                layers, result, _ = self.convert(state, prefix=prefix)
                self.assertEqual(layers, dict.fromkeys((prefix + k for k in official_layers(1)), CONVROT))
                for layer in layers:
                    self.assertEqual(result[layer + '.weight'].dtype, torch.int8, layer)

    def comfy_model(self, operations, **options):
        from comfy.ldm.trellis2.model import Trellis2
        projections = {f'image_attn_mode_{name}': 'proj' for name in ('structure', 'shape', 'texture')}
        return Trellis2(resolution=64, init_txt_model=True, ml_in_channels=3088, visibility_channels=2,
                        texture_guide_channels=34, **projections, operations=operations, **options)

    def test_comfy_model_selects_the_official_layers(self):
        ops, _ = load_comfy_cpu()
        from comfy import model_detection
        state = self.comfy_model(ops.disable_weight_init, proj_in_channels_structure=1024,
                                 proj_in_channels_shape=2048, proj_in_channels_texture=2048,
                                 device='meta', dtype=torch.bfloat16).state_dict()
        shapes = {k: tuple(v.shape) for k, v in state.items()}
        self.assertEqual(shapes, full_layout())
        for name, shape in headers()['sdforcer'].items():
            self.assertEqual(shapes[name], shape, name)
        config = model_detection.detect_unet_config(state, '')
        self.assertEqual({k: config[k] for k in ('image_model', 'ml_in_channels', 'visibility_channels',
                                                 'texture_guide_channels')},
                         {'image_model': 'trellis2', 'ml_in_channels': 3088, 'visibility_channels': 2,
                          'texture_guide_channels': 34})
        self.assertEqual(selected(shapes, FORMAT_INT8)[1], official_layers())

    def test_converted_model_loads_and_runs_every_stage_in_comfy(self):
        ops, utils = load_comfy_cpu()
        from comfy import model_detection
        options = dict(model_channels=256, cond_channels=256, num_blocks=1, num_heads=4, mlp_ratio=4,
                       proj_in_channels_structure=256, proj_in_channels_shape=512, proj_in_channels_texture=512,
                       device='cpu', dtype=torch.float32)
        state = small_state(1)
        base = self.comfy_model(ops.disable_weight_init, **options)
        base.load_state_dict(state, strict=True)
        g = torch.Generator().manual_seed(2)
        coords = torch.cat([torch.zeros(27, 1), torch.cartesian_prod(*[torch.arange(3)] * 3)], dim=1).int()
        context, ml = torch.randn(1, 5, 256, generator=g), torch.randn(27, 3088, generator=g)
        dense = dict(x=torch.randn(1, 32, 16, 16, 16, generator=g),
                     trellis2_proj_feats=torch.randn(1, 4096, 256, generator=g))
        sparse, slat = torch.randn(1, 32, 27, 1, generator=g), torch.randn(27, 32, generator=g)
        projection, guide = torch.randn(27, 512, generator=g), torch.randn(27, 34, generator=g)
        visibility = torch.rand(27, 2, generator=g)

        def run(model, stage):
            inputs = dict(timestep=torch.tensor([.5]), context=context, embeds=context)
            if stage == 'structure_generation':
                return model(**inputs, **dense)
            flow = {'shape_generation_512': model.img2shape_512, 'shape_generation': model.img2shape,
                    'texture_generation': model.shape2txt}[stage]
            features = flow.add_ml_feats(projection, ml)  # reads ml_adapter.weight outside its forward
            if stage == 'shape_generation_512':
                features = torch.cat([features, visibility], dim=-1)
            return model(x=sparse, **inputs, trellis2_coords=coords, trellis2_generation_mode=stage,
                         trellis2_proj_feats=features, trellis2_shape_slat=slat, trellis2_texture_guide=guide)

        for fmt, limit in (('int8-convrot', .05), ('w4a8', .3)):
            layers, result, metadata = self.convert(state, fmt)
            self.assertEqual(set(layers), official_layers(1))
            self.assertEqual(model_detection.detect_unet_config(result, '')['ml_in_channels'], 3088)
            result, _ = utils.convert_old_quants(result, metadata=metadata)
            native = self.comfy_model(ops.mixed_precision_ops(compute_dtype=torch.float32), **options)
            native.load_state_dict(result, strict=True)
            for stage in ('structure_generation', 'shape_generation_512', 'shape_generation', 'texture_generation'):
                with self.subTest(format=fmt, stage=stage), torch.inference_mode():
                    expected, actual = run(base, stage), run(native, stage)
                    self.assertGreater(float(expected.norm()), 0)
                    self.assertLess(float((actual - expected).norm() / expected.norm()), limit)


if __name__ == '__main__':
    unittest.main()
