"""SenseNova U1.6: official INT8 selection and conversion on synthetic tensors.

The layer set was read from the header of Comfy-Org's
``sensenova_u1.6_8b_mot_int8_convrot.safetensors`` (590 INT8 weights). No real
weight is used, so nothing here measures quality or loads the model in ComfyUI.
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
from native_quantizer.architectures.reference import recipe_from_header
from native_quantizer.checkpoint_io.reader import RawSafetensorsFile
from native_quantizer.identity import FORMAT_INT8, FORMAT_MIXED
from native_quantizer.metadata import METADATA_KEY_QUANT, read_quant_metadata
from native_quantizer.options import ConversionOptions
from native_quantizer.planning.classification import classify_tensors
from native_quantizer.planning.types import DecisionKind
from native_quantizer.testing.self_tests import _ckpt
from tests.support import isolated_module as setUpModule

CONVROT = {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}
HEADS = ('embed_tokens', 'lm_head')


def shapes(layers=42, hidden=4096, kv=1024, ffn=12288, vocab=151936):
    """The U1.6 8B MoT tensor layout, as in the official BF16 and INT8 headers."""
    s = {}
    for i in range(layers):
        block = f'language_model.model.layers.{i}.'
        for g in ('', '_mot_gen'):
            s.update({block + f'self_attn.q_proj{g}.weight': (hidden, hidden),
                      block + f'self_attn.k_proj{g}.weight': (kv, hidden),
                      block + f'self_attn.v_proj{g}.weight': (kv, hidden),
                      block + f'self_attn.o_proj{g}.weight': (hidden, hidden),
                      block + f'mlp{g}.gate_proj.weight': (ffn, hidden),
                      block + f'mlp{g}.up_proj.weight': (ffn, hidden),
                      block + f'mlp{g}.down_proj.weight': (hidden, ffn),
                      block + f'input_layernorm{g}.weight': (hidden,),
                      block + f'post_attention_layernorm{g}.weight': (hidden,),
                      block + f'self_attn.q_norm{g}.weight': (128,),
                      block + f'self_attn.k_norm{g}.weight': (128,)})
    s.update({'language_model.model.embed_tokens.weight': (vocab, hidden),
              'language_model.lm_head.weight': (vocab, hidden),
              'language_model.model.norm.weight': (hidden,),
              'language_model.model.norm_mot_gen.weight': (hidden,),
              'fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight': (hidden, 3, 32, 32),
              'fm_modules.fm_head.conv1.weight': (hidden, hidden, 1, 1),
              'vision_model.embeddings.patch_embedding.weight': (hidden, 3, 32, 32)})
    return s


def official_layers(layers=42):
    """(Linears any format selects, the INT8-only token embedding and output head)."""
    main = set()
    for i in range(layers):
        block = f'language_model.model.layers.{i}.'
        for g in ('', '_mot_gen'):
            main |= {block + f'self_attn.{n}_proj{g}' for n in 'qkvo'}
            main |= {block + f'mlp{g}.{n}_proj' for n in ('gate', 'up', 'down')}
    return main, {'language_model.model.embed_tokens', 'language_model.lm_head'}


def selected(tensors, native_algorithm=None):
    info = _ckpt(list(tensors.items()))
    detection = detect_architecture(info)
    return detection.architecture, {d.name.removesuffix('.weight') for d in classify_tensors(
        info, detection, FORMAT_MIXED, None, [], [], [], None, None,
        native_algorithm=native_algorithm) if d.kind == DecisionKind.QUANTIZE}


class SenseNovaU1Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def convert(self, state, name, **options):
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
            header = json.loads(st.metadata().get(METADATA_KEY_QUANT, '{"layers": {}}'))
        for key, value in state.items():
            if key.removesuffix('.weight') not in layers:
                self.assertEqual(result[key].dtype, value.dtype, key)
                self.assertTrue(torch.equal(result[key], value), key)
        # ComfyUI renames SenseNova keys before reading quant metadata, so every
        # layer config must travel inline with its weight, none in the header.
        self.assertEqual(header['layers'], {})
        self.assertTrue(all(f'{layer}.comfy_quant' in result for layer in layers))
        return layers, result

    def test_full_layout_selects_the_official_layers(self):
        main, heads = official_layers()
        for prefix in ('', 'model.diffusion_model.'):
            with self.subTest(prefix=prefix):
                tensors = {prefix + k: v for k, v in shapes().items()}
                architecture, int8 = selected(tensors, FORMAT_INT8)
                self.assertEqual(architecture, 'sensenova_u15')
                self.assertEqual(int8, {prefix + k for k in main | heads})
                self.assertEqual(len(int8), 590)
                # No lower-bit official file exists: other formats keep the vocabulary layers.
                self.assertEqual(selected(tensors)[1], {prefix + k for k in main})

    def small_state(self):
        g = torch.Generator().manual_seed(16)
        layout = shapes(layers=2, hidden=256, kv=128, ffn=512, vocab=512)
        return {k: (torch.ones(v) if len(v) == 1 else torch.randn(v, generator=g) * .03).to(torch.bfloat16)
                for k, v in layout.items()}

    def test_int8_convrot_and_w4a8_conversion(self):
        state = self.small_state()
        main, heads = official_layers(layers=2)
        layers, result = self.convert(state, 'int8')
        self.assertEqual(layers, dict.fromkeys(main | heads, CONVROT))
        for layer in main | heads:
            self.assertEqual(result[layer + '.weight'].dtype, torch.int8, layer)
        layers, _ = self.convert(state, 'w4a8', format='w4a8')
        self.assertEqual(set(layers), main)

    def test_reference_recipe_reproduces_per_layer_settings(self):
        # The official block-0 mlp.down_proj config is 108 bytes, consistent with an
        # extra full_precision_matrix_mult flag. Only a recipe can carry that.
        state = self.small_state()
        layers, _ = self.convert(state, 'reference')
        special = 'language_model.model.layers.0.mlp.down_proj'
        layers[special] = {**CONVROT, 'full_precision_matrix_mult': True}
        with RawSafetensorsFile(str(self.root / 'reference.safetensors')) as raw:
            names = {torch.int8: 'I8', torch.uint8: 'U8', torch.float32: 'F32', torch.bfloat16: 'BF16'}
            header = {k: {'dtype': names[v[0]], 'shape': list(v[1])} for k, v in raw.entries.items()}
        source = {'repo': 'Comfy-Org/SenseNova-U1', 'revision': 'c' * 40,
                  'file': 'sensenova_u1.6_8b_mot_int8_convrot.safetensors'}
        path = self.root / 'recipe.json'
        path.write_text(json.dumps(recipe_from_header(header, layers, source)))
        exact, _ = self.convert(state, 'exact', reference_recipe=str(path))
        self.assertEqual(exact, layers)


if __name__ == '__main__':
    unittest.main()
