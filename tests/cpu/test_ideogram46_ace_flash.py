"""Ideogram 4.6 and ACE Music V1 Flash: official INT8 selection on synthetic tensors.

Layer sets were read from the official INT8 ConvRot headers (Ideogram 4/4.6: 204
layers; ACE Music Flash: 150 in each of its four stacks). No real weight is used,
so nothing here measures quality.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from native_quantizer import api
from native_quantizer.architectures.detection import detect_architecture
from native_quantizer.architectures.policies import get_family
from native_quantizer.architectures.reference import recipe_from_header
from native_quantizer.checkpoint_io.reader import RawSafetensorsFile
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
CONVROT = {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}
IDEOGRAM_BLOCK = ('attention.qkv', 'attention.o', 'feed_forward.w1', 'feed_forward.w2', 'feed_forward.w3')
HYBRID_MLP = ('mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
HYBRID_LINEAR = ('linear_attn.in_proj_qkv', 'linear_attn.in_proj_z', 'linear_attn.out_proj')
HYBRID_FULL = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj')


def hybrid_layers(prefix, indices):
    """Officially quantized layers of a Qwen3.5 hybrid stack (every 4th block is full attention)."""
    return {f'{prefix}layers.{i}.{name}' for i in indices
            for name in HYBRID_MLP + (HYBRID_FULL if i % 4 == 3 else HYBRID_LINEAR)}


def hybrid_state(prefix, index, generator):
    shapes = {'input_layernorm.weight': (256,), 'post_attention_layernorm.weight': (256,),
              'mlp.gate_proj.weight': (512, 256), 'mlp.up_proj.weight': (512, 256), 'mlp.down_proj.weight': (256, 512)}
    if index % 4 == 3:
        shapes.update({'self_attn.q_proj.weight': (512, 256), 'self_attn.k_proj.weight': (256, 256),
                       'self_attn.v_proj.weight': (256, 256), 'self_attn.o_proj.weight': (256, 256),
                       'self_attn.q_norm.weight': (128,), 'self_attn.k_norm.weight': (128,)})
    else:
        shapes.update({'linear_attn.in_proj_qkv.weight': (768, 256), 'linear_attn.in_proj_z.weight': (256, 256),
                       'linear_attn.out_proj.weight': (256, 256), 'linear_attn.in_proj_a.weight': (2, 256),
                       'linear_attn.in_proj_b.weight': (2, 256), 'linear_attn.conv1d.weight': (768, 1, 4),
                       'linear_attn.A_log': (2,), 'linear_attn.dt_bias': (2,), 'linear_attn.norm.weight': (128,)})
    if prefix.startswith(DIT) and index >= 18:
        shapes.update({'refiner_key': (16, 256), 'refiner_value': (16, 256), 'refiner_scale': ()})
    return {f'{prefix}layers.{index}.{name}': (torch.ones(shape) if 'norm' in name or not shape
                                               else torch.randn(shape, generator=generator) * .05)
            for name, shape in shapes.items()}


def ace_state():
    g = torch.Generator().manual_seed(46)
    state = {DIT + name: torch.randn(shape, generator=g) * .05 for name, shape in {
        'embeddings.hk_music_token_embed.weight': (64, 512), 'embeddings.hk_music_token_pair_proj.weight': (256, 512),
        'embeddings.time_embed.weight': (64, 256), 'embeddings.mask_embed.weight': (2, 256),
        'proj_in.weight': (256, 1024), 'proj_out.weight': (256, 256), 'flow_head.weight': (128, 256),
        'target_proj.weight': (256, 128), 'src_proj.weight': (256, 128), 'prompt_proj.weight': (256, 256),
        'lyric_proj.weight': (256, 256), 't_embed.mlp.0.weight': (256, 256), 't_embed.mlp.2.weight': (256, 256),
        'vocal_ref_encoder.null_token': (1, 1, 256)}.items()}
    for index in (0, 3, 18, 23):
        state.update(hybrid_state(DIT, index, g))
    for stack in ('lm', 'lyrics_encoder', 'prompt_encoder'):
        for index in (0, 3):
            state.update(hybrid_state(f'text_encoders.{stack}.', index, g))
        state[f'text_encoders.{stack}.embed_tokens.weight'] = torch.randn(64, 256, generator=g)
    state.update({'text_encoders.lm.projection.weight': torch.randn(256, 256, generator=g),
                  'text_encoders.lm.initial_state.weight': torch.randn(64, 256, generator=g),
                  'vae.output_conv.weight': torch.randn(2, 128, 7, 7, generator=g)})
    state = {name: value.bfloat16() for name, value in state.items()}
    state['text_encoders.ace_lm_tokenizer_json'] = torch.arange(32, dtype=torch.uint8)
    return state


def selected(shapes, native_algorithm=None, components='auto'):
    info = _ckpt(list(shapes.items()))
    detection = detect_architecture(info)
    return detection, {d.name.removesuffix('.weight') for d in classify_tensors(
        info, detection, FORMAT_MIXED, None, [], [], [], None, None, components=components,
        native_algorithm=native_algorithm) if d.kind == DecisionKind.QUANTIZE}


class OfficialFamilyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def convert(self, state, name='output', **options):
        source, output = self.root / 'source.safetensors', self.root / f'{name}.safetensors'
        save_file(state, str(source), metadata={'format': 'pt'})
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

    def ideogram_model(self, operations, variant='4.6', **options):
        from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel
        return Ideogram4Transformer2DModel(**{**dict(
            num_layers=1, num_attention_heads=1, attention_head_dim=256, intermediate_size=512, adaln_dim=256,
            llm_features_dim=256, ref_in_channels=512 if variant == '4.6' else None,
            dtype=torch.float32, device='cpu', operations=operations), **options})

    def ideogram_state(self, ops, variant='4.6'):
        g = torch.Generator().manual_seed(4)
        return {name: (torch.ones_like(value) if 'norm' in name else torch.randn(value.shape, generator=g) * .05)
                for name, value in self.ideogram_model(ops.disable_weight_init, variant).state_dict().items()}

    def test_ace_partial_or_incoherent_signature_refuses(self):
        fixture = headers()['ace_music_flash']
        broken = [{k: v for k, v in fixture.items() if k != missing} for missing in fixture]
        broken += [dict(fixture, **{name: shape}) for name, shape in (
            ('layers.23.refiner_key', (15, 256)), ('proj_in.weight', (256, 1023)),
            ('layers.3.self_attn.q_proj.weight', (512, 255)), ('flow_head.weight', (128, 255)))]
        # The Qwen3.5 fallback marker must not claim a damaged ACE DiT.
        for tensors in broken:
            with self.subTest(tensors=sorted(tensors)), self.assertRaises(UnknownArchitectureError):
                detect_architecture(_ckpt([*tensors.items(), ('layers.0.linear_attn.A_log', (2,))]))

    def test_ideogram_variants_and_incoherent_references(self):
        base = {'embed_image_indicator.weight': (2, 256), 'final_layer.linear.weight': (128, 256),
                'layers.0.attention.qkv.weight': (768, 256)}
        refs = {'ref_latent_proj.weight': (256, 512), 'reference_latent_indicator.weight': (2, 256)}
        for tensors, variant in ((base, '4'), ({**base, **refs}, '4.6')):
            detection = detect_architecture(_ckpt(list(tensors.items())))
            self.assertEqual((detection.architecture, detection.classifier_info['variant']), ('ideogram4', variant))
        for broken in ({**base, 'ref_latent_proj.weight': (256, 512)},
                       {**base, 'reference_latent_indicator.weight': (2, 256)},
                       {**base, **refs, 'ref_latent_proj.weight': (256, 128)},
                       {**base, **refs, 'reference_latent_indicator.weight': (2, 255)}):
            with self.subTest(tensors=sorted(broken)), self.assertRaises(UnknownArchitectureError):
                detect_architecture(_ckpt(list(broken.items())))

    def test_full_native_layouts_select_the_official_layers(self):
        ops, _ = load_comfy_cpu()
        from comfy.ldm.ace.music_flash import AceMusicFlashDiT
        from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel
        meta = dict(device='meta', dtype=torch.bfloat16, operations=ops.disable_weight_init)
        shapes = lambda model: {k: tuple(v.shape) for k, v in model.state_dict().items()}

        main = {f'layers.{i}.{name}' for i in range(34) for name in IDEOGRAM_BLOCK}
        modulation = {f'layers.{i}.adaln_modulation' for i in range(34)}
        for variant, refs in (('4', None), ('4.6', 512)):
            native = shapes(Ideogram4Transformer2DModel(ref_in_channels=refs, **meta))
            detection, int8 = selected(native, FORMAT_INT8)
            self.assertEqual(detection.classifier_info['variant'], variant)
            self.assertEqual(int8, main | modulation)
            self.assertEqual(len(int8), 204)
            # The official 4-bit file keeps modulation at 8 bits: planned formats leave it alone.
            self.assertEqual(selected(native)[1], main)

        native = {DIT + k: v for k, v in shapes(AceMusicFlashDiT(**meta)).items()}
        detection, dit = selected(native, FORMAT_INT8)
        self.assertEqual(detection.architecture, 'ace_music_flash')
        self.assertEqual(dit, hybrid_layers(DIT, range(24)))
        self.assertEqual(len(dit), 150)

    def test_ace_bundle_components(self):
        state = ace_state()
        dit = hybrid_layers(DIT, (0, 3, 18, 23))
        text = set().union(*(hybrid_layers(f'text_encoders.{stack}.', (0, 3))
                             for stack in ('lm', 'lyrics_encoder', 'prompt_encoder')))
        self.assertEqual(set(self.convert(state, 'dit')[0]), dit)
        layers, result, _ = self.convert(state, 'bundle', components='all')
        self.assertEqual(layers, dict.fromkeys(dit | text, CONVROT))
        # A single-file checkpoint is split by prefix, so configs must travel inline.
        self.assertTrue(all(f'{layer}.comfy_quant' in result for layer in layers))
        self.assertEqual(set(self.convert(state, 'w4a8', format='w4a8', components='all')[0]), dit | text)

    def test_ace_blocks_load_and_run_natively(self):
        ops, utils = load_comfy_cpu()
        from comfy import model_detection
        from comfy.ldm.ace.music_flash import RefinerBlock
        from comfy.ldm.modules.attention import optimized_attention
        from comfy.text_encoders.llama import precompute_freqs_cis, rope_matrix
        from comfy.text_encoders.qwen35 import Qwen35Config, Qwen35TransformerBlock
        state = ace_state()
        config = Qwen35Config(hidden_size=256, intermediate_size=512, num_attention_heads=2, num_key_value_heads=2,
                              head_dim=128, linear_num_key_heads=2, linear_num_value_heads=2)
        _, result, metadata = self.convert(state, components='all')
        self.assertEqual(model_detection.detect_unet_config(result, DIT), {'audio_model': 'ace_music_flash'})
        result, _ = utils.convert_old_quants(result, metadata=metadata)
        x = torch.randn(1, 8, 256, generator=torch.Generator().manual_seed(1))

        def run(prefix, index, tensors, operations):
            refiner = prefix == DIT and index >= 18
            block = (RefinerBlock if refiner else Qwen35TransformerBlock)(config, index, 'cpu', torch.float32, operations)
            scope = f'{prefix}layers.{index}.'
            block.load_state_dict({k[len(scope):]: (v.float() if v.is_floating_point() else v)
                                   for k, v in tensors.items() if k.startswith(scope)}, strict=True)
            # The model uses 256-wide heads; these narrow blocks need the matching rotary width.
            freqs = rope_matrix(precompute_freqs_cis(32, torch.arange(8)[None], 10000000))
            with torch.inference_mode():
                if refiner:
                    return block(x.clone(), freqs, 2, index % 4 == 1)
                return block(x.clone(), freqs_cis=freqs, optimized_attention=optimized_attention)[0]

        for prefix, index in ((DIT, 0), (DIT, 3), (DIT, 18), (DIT, 23),
                              ('text_encoders.lm.', 0), ('text_encoders.prompt_encoder.', 3)):
            with self.subTest(prefix=prefix, index=index):
                expected = run(prefix, index, state, ops.disable_weight_init)
                actual = run(prefix, index, result, ops.mixed_precision_ops(compute_dtype=torch.float32))
                self.assertLess(float((actual - expected).norm() / (expected - x).norm()), .05)

    def test_ideogram_loads_and_runs_natively(self):
        ops, utils = load_comfy_cpu()
        from comfy import model_detection
        main = {f'layers.0.{name}' for name in IDEOGRAM_BLOCK}
        g = torch.Generator().manual_seed(2)
        inputs = dict(x=torch.randn(1, 128, 2, 2, generator=g), timesteps=torch.tensor([.5]),
                      context=torch.randn(1, 8, 256, generator=g))
        for variant in ('4', '4.6'):
            state = self.ideogram_state(ops, variant)
            refs = {'ref_latents': [torch.randn(1, 128, 2, 2, generator=g)]} if variant == '4.6' else {}
            base = self.ideogram_model(ops.disable_weight_init, variant)
            base.load_state_dict(state, strict=True)
            with torch.inference_mode():
                expected = base(**inputs, **refs)
            for fmt, layers_expected, limit in (('int8-convrot', main | {'layers.0.adaln_modulation'}, .05),
                                                ('w4a8', main, .25)):
                with self.subTest(variant=variant, format=fmt):
                    layers, result, metadata = self.convert(state, f'{variant}-{fmt}', format=fmt)
                    self.assertEqual(set(layers), layers_expected)
                    self.assertEqual(model_detection.detect_unet_config(result, '').get('ref_in_channels'),
                                     512 if variant == '4.6' else None)
                    result, _ = utils.convert_old_quants(result, metadata=metadata)
                    native = self.ideogram_model(ops.mixed_precision_ops(compute_dtype=torch.float32), variant)
                    native.load_state_dict(result, strict=True)
                    with torch.inference_mode():
                        actual = native(**inputs, **refs)
                    self.assertLess(float((actual - expected).norm() / expected.norm()), limit)

    def test_int8_only_rule_leaves_other_resume_identities_unchanged(self):
        self.assertIn('quantize_int8_only', get_family('ideogram4').to_dict())
        self.assertNotIn('quantize_int8_only', get_family('flux').to_dict())

    def test_exact_recipe_round_trip_from_first_party_reference(self):
        state = {name: torch.randn(shape, generator=torch.Generator().manual_seed(9)) * .05 for name, shape in {
            'embed_image_indicator.weight': (2, 256), 'final_layer.linear.weight': (128, 256),
            'ref_latent_proj.weight': (256, 512), 'reference_latent_indicator.weight': (2, 256),
            'layers.0.attention.qkv.weight': (768, 256), 'layers.0.adaln_modulation.weight': (1024, 256)}.items()}
        layers, _, _ = self.convert(state, 'reference')
        with RawSafetensorsFile(str(self.root / 'reference.safetensors')) as raw:
            names = {torch.int8: 'I8', torch.uint8: 'U8', torch.float32: 'F32'}
            header = {k: {'dtype': names[v[0]], 'shape': list(v[1])} for k, v in raw.entries.items()}
        source = {'repo': 'ideogram-ai/Ideogram-4.6-dev-Comfy', 'revision': 'b' * 40, 'file': 'x_int8.safetensors'}
        path = self.root / 'recipe.json'
        path.write_text(json.dumps(recipe_from_header(header, layers, source)))
        self.assertEqual(self.convert(state, 'exact', reference_recipe=str(path))[0], layers)

    def test_gated_reference_login_is_not_forwarded_on_redirect(self):
        from scripts import read_comfy_org_recipe as extractor
        seen = []

        class Response(io.BytesIO):
            status, headers = 206, {'Content-Range': 'bytes 0-7/100'}

        def urlopen(request, timeout):
            seen.append(request)
            return Response(b'12345678')
        with patch.object(extractor.urllib.request, 'urlopen', urlopen):
            extractor.read_range('https://huggingface.co/x', 0, 7, 'size', 'secret')
            extractor.read_range('https://huggingface.co/x', 0, 7, 'size')
        self.assertEqual(seen[0].unredirected_hdrs, {'Authorization': 'Bearer secret'})
        self.assertNotIn('Authorization', seen[0].headers)
        self.assertEqual(seen[1].unredirected_hdrs, {})


if __name__ == '__main__':
    unittest.main()
