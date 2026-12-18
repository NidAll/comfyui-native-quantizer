"""Kandinsky-ImageSR-2.0 in stock ComfyUI: routing, the vendor INT8 selection and a native load.

ComfyUI added the ``KandinskyImageSR`` class in 8c2306cc: its Kandinsky 5 DiT built with
``baked_timesteps``, which is the upstream release's split Q/K/V layout with a BF16
``visual_modulation_table``, an F32 ``xattn_bias_table`` and a ``time_embed_table``. The
``kandinsky_imagesr2`` family already detects that layout. The vendor's INT8 and W4A8
ConvRot files (kandinskylab) quantize 6 linears in each of the 50 blocks (300), read
from their headers only. Nothing here uses a real weight or measures image quality.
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
from native_quantizer.identity import FORMAT_INT8, FORMAT_MIXED
from native_quantizer.metadata import read_quant_metadata
from native_quantizer.options import ConversionOptions
from native_quantizer.planning.classification import classify_tensors
from native_quantizer.planning.types import DecisionKind
from native_quantizer.testing.self_tests import _ckpt
from tests.cpu.test_architecture_detection import headers
from tests.support import isolated_module as setUpModule, load_comfy_cpu

CONVROT = {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}
LINEARS = ('self_attention.to_query', 'self_attention.to_key', 'self_attention.to_value',
           'self_attention.out_layer', 'feed_forward.in_layer', 'feed_forward.out_layer')


def official_layers(blocks):
    return {f'visual_transformer_blocks.{b}.{name}' for b in range(blocks) for name in LINEARS}


def selection(shapes, native_algorithm=None):
    info = _ckpt(list(shapes.items()))
    detection = detect_architecture(info)
    return detection, {d.name.removesuffix('.weight') for d in classify_tensors(
        info, detection, FORMAT_MIXED, None, [], [], [], None, None,
        native_algorithm=native_algorithm) if d.kind == DecisionKind.QUANTIZE}


def imagesr(operations, device, dtype, model_dim=2560, ff_dim=10240, time_dim=512, blocks=50):
    from comfy.ldm.kandinsky5.model import Kandinsky5
    from comfy.supported_models import KandinskyImageSR
    return Kandinsky5(in_visual_dim=16, out_visual_dim=16, time_dim=time_dim, model_dim=model_dim,
                      ff_dim=ff_dim, num_visual_blocks=blocks, device=device, dtype=dtype,
                      operations=operations, **KandinskyImageSR.unet_extra_config)


class KandinskyImageSRTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_comfy_class_aliases_the_family_and_only_its_layout_names_comfyui(self):
        self.assertEqual(get_family('KandinskyImageSR').family, 'kandinsky_imagesr2')
        # The folded fused fixture is a pack-only conversion; stock ComfyUI cannot build it.
        detection = detect_architecture(_ckpt(list(headers()['kandinsky_imagesr2'].items())))
        self.assertEqual(detection.classifier_info['native_loader'], 'ComfyUI-Kandinsky-ImageSR2')

    def test_comfy_model_routes_and_selects_the_vendor_layers(self):
        ops, _ = load_comfy_cpu()
        from comfy import model_detection
        state = imagesr(ops.disable_weight_init, 'meta', torch.bfloat16).state_dict()
        native = {k: tuple(v.shape) for k, v in state.items()}
        # Same 707 names and shapes as the upstream BF16 transformer header.
        self.assertEqual(len(native), 707)
        for name, shape in {'visual_transformer_blocks.49.visual_modulation_table': (26, 15360),
                            'visual_transformer_blocks.0.xattn_bias_table': (26, 2560),
                            'time_embed_table': (26, 512), 'out_layer.modulation.out_layer.weight': (5120, 512),
                            'visual_embeddings.in_layer.weight': (2560, 64)}.items():
            self.assertEqual(native[name], shape, name)
        self.assertEqual(model_detection.detect_unet_config(state, ''), {
            'image_model': 'kandinsky5', 'use_text': False, 'model_dim': 2560, 'ff_dim': 10240,
            'num_visual_blocks': 50})
        self.assertEqual(type(model_detection.model_config_from_unet(state, '')).__name__, 'KandinskyImageSR')
        for prefix in ('', 'model.diffusion_model.'):
            shapes = {prefix + k: v for k, v in native.items()}
            for algorithm in (None, FORMAT_INT8):
                with self.subTest(prefix=prefix, algorithm=algorithm):
                    detection, chosen = selection(shapes, algorithm)
                    self.assertEqual(detection.architecture, 'kandinsky_imagesr2')
                    self.assertEqual(detection.confidence, 'high')
                    self.assertEqual({k: detection.classifier_info[k] for k in ('layout', 'modulation', 'native_loader')},
                                     {'layout': 'split', 'modulation': 'table', 'native_loader': 'ComfyUI'})
                    self.assertEqual(chosen, {prefix + k for k in official_layers(50)})

    def test_converted_model_loads_and_runs_in_comfy(self):
        ops, utils = load_comfy_cpu()
        from comfy import model_detection
        g = torch.Generator().manual_seed(5)
        small = dict(model_dim=256, ff_dim=512, time_dim=64, blocks=2)
        base = imagesr(ops.disable_weight_init, 'cpu', torch.float32, **small)
        state = {k: (torch.ones_like(v) if k.endswith('norm.weight') else torch.randn(v.shape, generator=g) * .05)
                 for k, v in base.state_dict().items()}
        base.load_state_dict(state, strict=True)
        x, timestep = torch.randn(2, 16, 8, 8, generator=g), torch.tensor([60., 300.])
        with torch.inference_mode():
            expected = base(x, timestep)
        source = self.root / 'source.safetensors'
        save_file(state, str(source), metadata={'format': 'pt'})
        # Only INT8 ConvRot: the family's 0.03 reconstruction gate rejects W4A8 (about 0.07 here).
        for fmt, limit in (('int8-convrot', .05),):
            with self.subTest(format=fmt):
                output = self.root / f'{fmt}.safetensors'
                options = ConversionOptions(model=str(source), output=str(output), format=fmt, device='cpu',
                                            target_runtime='cpu', max_memory='16M', validate=True,
                                            progress='off', log_level='error')
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(api.convert(options), 0)
                self.assertTrue(api.verify_output(str(output))['ok'])
                layers = read_quant_metadata(str(output))['layers']
                self.assertEqual(set(layers), official_layers(2))
                self.assertEqual(layers, dict.fromkeys(official_layers(2), CONVROT))
                with safe_open(str(output), framework='pt') as st:
                    result, metadata = {k: st.get_tensor(k) for k in st.keys()}, st.metadata()
                for key, value in state.items():
                    if key.removesuffix('.weight') not in layers:
                        self.assertEqual(result[key].dtype, value.dtype, key)
                        self.assertTrue(torch.equal(result[key], value), key)
                self.assertEqual(model_detection.detect_unet_config(result, ''), {
                    'image_model': 'kandinsky5', 'use_text': False, 'model_dim': 256, 'ff_dim': 512,
                    'num_visual_blocks': 2})
                result, _ = utils.convert_old_quants(result, metadata=metadata)
                native = imagesr(ops.mixed_precision_ops(compute_dtype=torch.float32), 'cpu', torch.float32, **small)
                native.load_state_dict(result, strict=True)
                with torch.inference_mode():
                    actual = native(x, timestep)
                for row in range(2):
                    error = float((actual[row] - expected[row]).norm() / expected[row].norm())
                    self.assertLess(error, limit)


if __name__ == '__main__':
    unittest.main()
