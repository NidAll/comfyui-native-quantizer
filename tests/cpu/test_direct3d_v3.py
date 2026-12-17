"""Direct3D-V3 1.0 and 1.1: official INT8 selection and a native forward on synthetic tensors.

The layer sets were read from the official INT8 ConvRot headers: 207 layers for 1.0
and 264 for 1.1, each the same in the 512, 1024 and 1536 files. No real weight is
used, so nothing here measures quality.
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
ATTENTION = ('to_q', 'to_k', 'to_v', 'out_proj')


def official_layers(depth, decoder_blocks):
    """Officially quantized layers: (those any format selects, the INT8-only modulation)."""
    main = {f'blocks.{i}.{attn}.{name}' for i in range(depth) for attn in ('attn1', 'attn2') for name in ATTENTION}
    main |= {f'blocks.{i}.mlp.{name}' for i in range(depth) for name in ('fc1', 'fc2')}
    main |= {f'blocks.{i}.skip_linear' for i in range(depth // 2 + 1, depth)}
    main |= {f'decoder.res_blocks.{i}.attn1.{name}' for i in range(decoder_blocks) for name in ATTENTION}
    main |= {f'decoder.res_blocks.{i}.{name}' for i in range(decoder_blocks) for name in ('compact_proj', 'compact_unproj')}
    return main, {f'blocks.{i}.adaLN_modulation.1' for i in range(depth)}


# From the official Comfy-Org Direct3D-v3 1.1 headers (22 blocks, 4 decoder channels).
# attn2.to_k is not shown on the header page; 5120 is ComfyUI's default context width,
# and the BF16 file size equals the parameter count of that layout plus its header.
HEADERS_1_1 = {
    'x_embedder.weight': (1536, 512), 't_embedder.mlp.2.weight': (1536, 6144),
    'blocks.0.attn1.to_q.weight': (1536, 1536), 'blocks.0.attn1.k_norm.weight': (96,),
    'blocks.0.attn2.to_k.weight': (1536, 5120), 'blocks.0.adaLN_modulation.1.weight': (9216, 1536),
    'decoder.input_proj.weight': (4, 1), 'decoder.res_blocks.0.compact_proj.weight': (1536, 2048),
}


def full_layout(depth, channels, decoder_blocks=2, width=1536, context=5120, patch_voxels=512):
    """Every weight of ComfyUI's Direct3DV3, written out without importing ComfyUI."""
    attention = {'to_q': (width, width), 'to_k': (width, width), 'to_v': (width, width), 'out_proj': (width, width),
                 'q_norm': (96,), 'k_norm': (96,)}
    shapes = {'x_embedder.weight': (width, patch_voxels), 't_embedder.mlp.0.weight': (4 * width, width),
              't_embedder.mlp.2.weight': (width, 4 * width)}
    for i in range(depth):
        block = {f'attn1.{k}': v for k, v in attention.items()}
        block |= {f'attn2.{k}': v for k, v in attention.items()}
        block |= {'attn2.to_k': (width, context), 'attn2.to_v': (width, context),
                  'norm1': (width,), 'norm2': (width,), 'norm3': (width,),
                  'mlp.fc1': (4 * width, width), 'mlp.fc2': (width, 4 * width),
                  'adaLN_modulation.1': (6 * width, width)}
        if i > depth // 2:
            block |= {'skip_norm': (width,), 'skip_linear': (width, 2 * width)}
        shapes |= {f'blocks.{i}.{k}.weight': v for k, v in block.items()}
    shapes['decoder.input_proj.weight'] = (channels, 1)
    for i in range(decoder_blocks):
        block = {f'attn1.{k}': v for k, v in attention.items()}
        block |= {'norm1': (channels,), 'norm2': (channels,),
                  'compact_proj': (width, patch_voxels * channels), 'compact_unproj': (patch_voxels * channels, width),
                  'mlp.fc1': (4 * channels, channels), 'mlp.fc2': (channels, 4 * channels),
                  'adaLN_modulation.1': (patch_voxels * 6 * channels, width)}
        shapes |= {f'decoder.res_blocks.{i}.{k}.weight': v for k, v in block.items()}
    shapes['decoder.final_layer.linear.weight'] = (1, channels)
    return shapes


def selected(shapes, native_algorithm=None):
    info = _ckpt(list(shapes.items()))
    detection = detect_architecture(info)
    return detection.architecture, {d.name.removesuffix('.weight') for d in classify_tensors(
        info, detection, FORMAT_MIXED, None, [], [], [], None, None,
        native_algorithm=native_algorithm) if d.kind == DecisionKind.QUANTIZE}


class Direct3DV3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def model(self, operations, depth=3, channels=8):
        from comfy.ldm.direct3d_v3.model import Direct3DV3
        # Heads stay 96 wide as in the real model; 4^3 patches keep the decoder 256-aligned.
        return Direct3DV3(hidden_size=768, context_dim=256, depth=depth, num_heads=8, patch_size=4,
                          decoder_channels=channels, num_decoder_blocks=1, device='cpu', dtype=torch.float32,
                          operations=operations)

    def convert(self, state, fmt):
        directory = Path(tempfile.mkdtemp(dir=self.root))
        source, output = directory / 'source.safetensors', directory / f'{fmt}.safetensors'
        save_file(state, str(source), metadata={'format': 'pt'})
        options = ConversionOptions(model=str(source), output=str(output), format=fmt, device='cpu',
                                    target_runtime='cpu', max_memory='64M', validate=True,
                                    progress='off', log_level='error')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(api.convert(options), 0)
        self.assertTrue(api.verify_output(str(output))['ok'])
        with safe_open(str(output), framework='pt') as st:
            return read_quant_metadata(str(output))['layers'], {k: st.get_tensor(k) for k in st.keys()}, st.metadata()

    def test_partial_or_incoherent_signature_refuses(self):
        fixture = headers()['direct3d_v3']
        required = [k for k in fixture if 't_embedder' not in k and 'k_norm' not in k]
        # What remains is still a complete Hunyuan3D 2.1 signature and must not be claimed by it.
        broken = [{k: v for k, v in fixture.items() if k != missing} for missing in required]
        broken += [dict(fixture, **{name: shape}) for name, shape in (
            ('decoder.res_blocks.0.compact_proj.weight', (1536, 2048)),
            ('decoder.res_blocks.0.compact_proj.weight', (1535, 4096)),
            ('decoder.input_proj.weight', (8, 3)), ('blocks.0.attn1.to_q.weight', (1536, 768)),
            ('blocks.0.attn2.to_k.weight', (768, 5120)),
            ('blocks.0.adaLN_modulation.1.weight', (3072, 1536)))]
        for tensors in broken:
            with self.subTest(tensors=tensors), self.assertRaises(UnknownArchitectureError):
                detect_architecture(_ckpt(list(tensors.items())))

    def test_versions_select_the_official_layers_without_comfyui(self):
        for version, depth, channels, count in (('1.0', 17, 8, 207), ('1.1', 22, 4, 264)):
            main, modulation = official_layers(depth, 2)
            for prefix in ('', 'model.diffusion_model.'):
                with self.subTest(version=version, prefix=prefix):
                    shapes = {prefix + k: v for k, v in full_layout(depth, channels).items()}
                    detection = detect_architecture(_ckpt(list(shapes.items())))
                    self.assertEqual(detection.architecture, 'direct3d_v3')
                    self.assertEqual(detection.classifier_info,
                                     {'depth': depth, 'decoder_channels': channels, 'variant': version})
                    architecture, int8 = selected(shapes, FORMAT_INT8)
                    self.assertEqual(int8, {prefix + k for k in main | modulation})
                    self.assertEqual(len(int8), count)
                    self.assertEqual(selected(shapes)[1], {prefix + k for k in main})
                    for name in ('x_embedder', 't_embedder.mlp.0', 'decoder.input_proj', 'decoder.final_layer.linear',
                                 'decoder.res_blocks.0.mlp.fc1', 'decoder.res_blocks.1.adaLN_modulation.1',
                                 f'blocks.{depth - 1}.skip_norm', 'blocks.0.attn1.k_norm'):
                        self.assertNotIn(prefix + name, int8)
        # Another depth is still ComfyUI's Direct3DV3 class, without a version.
        detection = detect_architecture(_ckpt(list(full_layout(4, 4, decoder_blocks=1).items())))
        self.assertEqual(detection.classifier_info, {'depth': 4, 'decoder_channels': 4})

    def test_small_1_1_conversion_validates_without_comfyui(self):
        g = torch.Generator().manual_seed(5)
        layout = full_layout(4, 4, width=256, context=256, patch_voxels=64)
        state = {name: torch.randn(shape, generator=g) * .03 for name, shape in layout.items()}
        main, modulation = official_layers(4, 2)
        layers, result, metadata = self.convert(state, 'int8-convrot')
        self.assertEqual(layers, dict.fromkeys(main | modulation, CONVROT))
        for key, value in state.items():
            if key.removesuffix('.weight') not in layers:
                self.assertEqual(result[key].dtype, value.dtype, key)
                self.assertTrue(torch.equal(result[key], value), key)
        detection = detect_architecture(_ckpt([(k, tuple(v.shape)) for k, v in state.items()]))
        self.assertEqual(detection.classifier_info, {'depth': 4, 'decoder_channels': 4})

    def test_1_1_header_fixture_matches_the_full_layout(self):
        layout = full_layout(22, 4)
        for name, shape in HEADERS_1_1.items():
            self.assertEqual(layout[name], shape, name)
        # The header fixture alone is complete: one block, no skips, 4 decoder channels.
        detection = detect_architecture(_ckpt(list(HEADERS_1_1.items())))
        self.assertEqual((detection.architecture, detection.classifier_info['decoder_channels']), ('direct3d_v3', 4))

    def test_1_1_partial_or_incoherent_layout_refuses(self):
        layout = full_layout(22, 4)
        broken = [{k: v for k, v in layout.items() if k != missing} for missing in (
            'decoder.res_blocks.0.compact_proj.weight', 'decoder.input_proj.weight', 'x_embedder.weight',
            'blocks.0.attn1.to_q.weight', 'blocks.0.attn2.to_k.weight', 'blocks.0.adaLN_modulation.1.weight',
            'blocks.15.skip_linear.weight')]
        broken += [dict(layout, **{name: shape}) for name, shape in (
            # 1.0's 8 channels against 1.1's 4-channel compact projection, and the reverse.
            ('decoder.input_proj.weight', (8, 1)), ('decoder.res_blocks.0.compact_proj.weight', (1536, 4096)),
            # 1.0 places the first skip after block 8; in 22 blocks block 11 is the middle one.
            ('blocks.11.skip_linear.weight', (1536, 3072)))]
        for tensors in broken:
            with self.subTest(changed=set(tensors) ^ set(layout)), self.assertRaises(UnknownArchitectureError):
                detect_architecture(_ckpt(list(tensors.items())))

    def test_full_native_layout_selects_the_official_layers(self):
        ops, _ = load_comfy_cpu()
        from comfy.ldm.direct3d_v3.model import Direct3DV3
        native = {k: tuple(v.shape) for k, v in Direct3DV3(
            device='meta', dtype=torch.float16, operations=ops.disable_weight_init).state_dict().items()}
        self.assertEqual(len(native), 526)
        for name, shape in headers()['direct3d_v3'].items():
            self.assertEqual(native[name], shape, name)
        main, modulation = official_layers(17, 2)
        for prefix in ('', 'model.diffusion_model.'):
            with self.subTest(prefix=prefix):
                shapes = {prefix + k: v for k, v in native.items()}
                architecture, int8 = selected(shapes, FORMAT_INT8)
                self.assertEqual(architecture, 'direct3d_v3')
                self.assertEqual(int8, {prefix + k for k in main | modulation})
                self.assertEqual(len(int8), 207)
                self.assertEqual(selected(shapes)[1], {prefix + k for k in main})

    def test_1_1_native_layout_and_comfyui_class(self):
        ops, _ = load_comfy_cpu()
        from comfy import model_detection
        from comfy.ldm.direct3d_v3.model import Direct3DV3
        native = {k: tuple(v.shape) for k, v in Direct3DV3(
            depth=22, decoder_channels=4, device='meta', dtype=torch.bfloat16,
            operations=ops.disable_weight_init).state_dict().items()}
        self.assertEqual(len(native), 664)
        weights = {k: v for k, v in native.items() if k.endswith('.weight')}
        self.assertEqual(weights, full_layout(22, 4))
        for prefix in ('', 'model.diffusion_model.'):
            with self.subTest(prefix=prefix):
                shapes = {prefix + k: v for k, v in native.items()}
                architecture, int8 = selected(shapes, FORMAT_INT8)
                self.assertEqual(architecture, 'direct3d_v3')
                self.assertEqual(len(int8), 264)
        state = {k: torch.empty(v, device='meta') for k, v in native.items()}
        unet_config = model_detection.detect_unet_config(state, '')
        self.assertEqual(unet_config, {'image_model': 'direct3d_v3', 'depth': 22, 'decoder_channels': 4})
        config = model_detection.model_config_from_unet_config(unet_config, state)
        self.assertEqual(type(config).__name__, 'Direct3DV3_1_1')

    def test_converted_model_loads_and_runs_natively(self):
        # 1.0's odd depth and 8 decoder channels, and 1.1's even depth and 4 channels.
        for depth, channels in ((3, 8), (4, 4)):
            with self.subTest(depth=depth, channels=channels):
                self.check_native_forward(depth, channels)

    def check_native_forward(self, depth, channels):
        ops, utils = load_comfy_cpu()
        from comfy import model_detection
        g = torch.Generator().manual_seed(3)
        base = self.model(ops.disable_weight_init, depth, channels)
        state = {name: (torch.ones_like(value) if 'norm' in name and name.endswith('weight')
                        else torch.randn(value.shape, generator=g) * .03) for name, value in base.state_dict().items()}
        base.load_state_dict(state, strict=True)
        # A 4^3 grid of occupied patches, so regular and shifted windows both split the tokens.
        coords = torch.cartesian_prod(*[torch.arange(4)] * 3)
        context = torch.randn(2, 5, 256, generator=g)
        context[1] = 0  # the uncond row takes the context-free branch
        inputs = dict(x=torch.randn(2, 64, len(coords), 1, generator=g), timestep=torch.tensor([500., 500.]),
                      context=context, direct3d_coords=coords, direct3d_coord_counts=[len(coords)],
                      direct3d_resolution=16)
        x0 = lambda model: inputs['x'] - .5 * model(**inputs)  # undo the velocity, which is dominated by x
        with torch.inference_mode():
            expected = x0(base)
        self.assertLess(float(expected.abs().max()), 1)  # the model clamps x0; a saturated one would hide errors
        main, modulation = official_layers(depth, 1)
        for fmt, names, limit in (('int8-convrot', main | modulation, .05), ('w4a8', main, .3)):
            with self.subTest(format=fmt):
                layers, result, metadata = self.convert(state, fmt)
                self.assertEqual(set(layers), names)
                if fmt == 'int8-convrot':
                    self.assertEqual(layers, dict.fromkeys(names, CONVROT))
                for key, value in state.items():
                    if key.removesuffix('.weight') not in layers:
                        self.assertEqual(result[key].dtype, value.dtype, key)
                        self.assertTrue(torch.equal(result[key], value), key)
                # ComfyUI reads the same configuration from the output as from the source.
                self.assertEqual(model_detection.detect_unet_config(result, ''),
                                 model_detection.detect_unet_config(state, ''))
                result, _ = utils.convert_old_quants(result, metadata=metadata)
                native = self.model(ops.mixed_precision_ops(compute_dtype=torch.float32), depth, channels)
                native.load_state_dict(result, strict=True)
                with torch.inference_mode():
                    actual = x0(native)
                for row in range(2):
                    error = float((actual[row] - expected[row]).norm() / expected[row].norm())
                    self.assertLess(error, limit)


if __name__ == '__main__':
    unittest.main()
