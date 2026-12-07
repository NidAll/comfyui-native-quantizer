"""Optional consumer checks: converted output loaded by each node pack's own code.

Every check builds a tiny synthetic checkpoint with the pack's real tensor
names, converts it with the public API and then loads the result through the
pack's loader functions on CPU. They prove name, shape and quantization-field
compatibility only; they say nothing about generation quality or speed.
Set ``COMFYUI_ROOT``; a pack that is not installed under ``custom_nodes`` is
skipped with its name.
"""
import contextlib
import importlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from native_quantizer import api
from native_quantizer.options import ConversionOptions
import comfyui_native_quantizer as q
from tests.support import isolated_module as setUpModule, load_comfy_cpu, comfyui_root


def _pack(name: str, alias: str):
    load_comfy_cpu()
    root = comfyui_root() / 'custom_nodes' / name
    if not root.is_dir():
        raise unittest.SkipTest(f'optional consumer pack {name} is not installed')
    if alias not in sys.modules:
        package = types.ModuleType(alias)
        package.__path__ = [str(root)]
        sys.modules[alias] = package
    return lambda module: importlib.import_module(f'{alias}.{module}')


def _random_state(module: torch.nn.Module, seed: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, value in module.state_dict().items():
        if not value.is_floating_point():
            state[name] = value.clone()
        elif 'norm' in name and name.endswith('.weight'):
            state[name] = torch.ones(value.shape)
        else:
            state[name] = torch.randn(value.shape, generator=generator) * .05
    return state


def _convert(test, state, directory, metadata=None, **options):
    work = Path(tempfile.mkdtemp(dir=directory))
    source, output = work / 'source.safetensors', work / 'output.safetensors'
    save_file(state, str(source), metadata=metadata)
    with contextlib.redirect_stdout(io.StringIO()):
        status = api.convert(ConversionOptions(
            model=str(source), output=str(output), device='cpu', target_runtime='cpu',
            max_memory='64M', validate=True, progress='off', log_level='error', **options))
    test.assertEqual(status, 0)
    test.assertTrue(api.verify_output(str(output))['ok'])
    with safe_open(str(output), framework='pt') as result:
        tensors = {name: result.get_tensor(name) for name in result.keys()}
        written_metadata = result.metadata() or {}
    layers = q.read_quant_metadata(str(output))['layers']
    test.assertTrue(layers)
    return output, tensors, written_metadata, layers


def _assert_linear_matches(test, linear, weight, bias=None, tolerance=0.08):
    x = torch.randn(3, weight.shape[1], generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        expected = torch.nn.functional.linear(x, weight.float(), None if bias is None else bias.float())
        actual = linear(x).float()
    error = ((actual - expected).norm() / expected.norm()).item()
    test.assertLess(error, tolerance)


class PackConsumerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_llada_image_int8_loader(self):
        load = _pack('LLaDa-Image_ComfyUI', '_quantizer_llada_pack')
        adapter = load('llada_gguf_adapter')
        transformer = load('llada.transformer_llada_image')
        config = {'all_f_patch_size': [1], 'all_patch_size': [1], 'axes_dims': [32, 48, 48],
                  'axes_lens': [64, 32, 32], 'cap_feat_dim': 64, 'dim': 256, 'in_channels': 16,
                  'n_heads': 2, 'n_layers': 1, 'n_refiner_layers': 1, 'norm_eps': 1e-5,
                  'qk_norm': True, 'rope_theta': 256.0, 'semantic_feat_dim': 64, 't_scale': 1000.0}
        source_model = transformer.LLaDAImageTransformer2DModel.from_config(config)
        state = _random_state(source_model, 31)
        detection = q.detect_architecture(q._ckpt([(k, tuple(v.shape)) for k, v in state.items()]))
        self.assertEqual(detection.architecture, 'llada_image')
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'transformer_config.json').write_text(json.dumps(config))
            for fmt in ('int8', 'int8-convrot'):
                with self.subTest(format=fmt):
                    _, tensors, _, layers = _convert(self, state, directory, format=fmt)
                    model = adapter._load_transformer_int8(dict(tensors), Path(directory), torch.float32)
                    quantized = [name for name, module in model.named_modules()
                                 if isinstance(module, adapter.LazyINT8Linear)]
                    self.assertEqual(sorted(quantized), sorted(layers))
                    self.assertTrue(any(name.startswith('layers.0.feed_forward') for name in quantized))
                    for name in ('layers.0.attention.to_q', 'noise_refiner.0.feed_forward.w2'):
                        module = model.get_submodule(name)
                        _assert_linear_matches(self, module, state[name + '.weight'])
                    for kept in ('all_x_embedder.1-1.weight', 'layers.0.adaLN_modulation.0.weight'):
                        self.assertTrue(torch.equal(tensors[kept], state[kept]), kept)

    def test_audio8_bundle_load_and_fusion(self):
        load = _pack('ComfyUI-Audio8', '_quantizer_audio8_pack')
        import comfy.ops
        model_module = load('audio8.model')
        artifact = load('audio8.artifact')
        config = {'vocab_size': 128, 'dim': 256, 'n_layer': 2, 'n_head': 4, 'n_local_heads': 2,
                  'head_dim': 64, 'intermediate_size': 512, 'max_seq_len': 64, 'rope_base': 10000.0,
                  'norm_eps': 1e-6, 'dropout': 0.0, 'attention_qkv_bias': True,
                  'attention_qk_norm': False, 'attention_o_bias': False, 'codebook_size': 8,
                  'num_codebooks': 3, 'semantic_begin_id': 100, 'semantic_end_id': 107,
                  'n_fast_layer': 1, 'fast_dim': 128, 'fast_n_head': 2, 'fast_n_local_heads': 1,
                  'fast_head_dim': 64, 'fast_intermediate_size': 256, 'fast_attention_qkv_bias': False,
                  'fast_attention_qk_norm': False, 'fast_attention_o_bias': False,
                  'norm_fastlayer_input': True, 'model_type': 'arktts'}
        reference = model_module.Audio8Model(config, torch.nn)
        state = {'model.' + k: v for k, v in _random_state(reference, 41).items()}
        token = b'{"version":"1.0"}'
        state[artifact.ASSET] = torch.tensor(list(token), dtype=torch.uint8)
        state['codec.test.weight'] = torch.ones(2)
        import hashlib
        metadata = {'audio8.format': artifact.FORMAT, 'audio8.config': json.dumps(config),
                    'audio8.tokenizer_sha256': hashlib.sha256(token).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            for fmt, group in (('int8', None), ('int8-convrot', 64)):
                with self.subTest(format=fmt):
                    output, tensors, written, layers = _convert(
                        self, state, directory, metadata=metadata, format=fmt, int8_convrot_groupsize=group)
                    self.assertEqual(written.get('audio8.format'), artifact.FORMAT)
                    artifact.inspect(output)
                    self.assertEqual(artifact.tokenizer_bytes(output), token)
                    self.assertFalse([n for n in layers if n.startswith(('model.fast_', 'codec.'))])
                    self.assertIn('model.layers.0.feed_forward.w1', layers)
                    operations = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
                    with torch.device('meta'):
                        model = model_module.Audio8Model(config, operations)
                    model.load_state_dict(artifact.read_component(output, 'model.', torch.float32),
                                          strict=True, assign=True)
                    model.fuse_projections()
                    block = model.layers[0]
                    _assert_linear_matches(self, block.attention.wqkv,
                                           state['model.layers.0.attention.wqkv.weight'],
                                           state['model.layers.0.attention.wqkv.bias'])
                    fused = torch.cat((state['model.layers.0.feed_forward.w1.weight'],
                                       state['model.layers.0.feed_forward.w3.weight']))
                    _assert_linear_matches(self, block.feed_forward.gate_up, fused)
                    for kept in ('model.fast_output.weight', 'model.fast_layers.0.attention.wqkv.weight',
                                 'codec.test.weight'):
                        self.assertTrue(torch.equal(tensors[kept], state[kept]), kept)

    def test_jeveration_trunk_and_heads_through_pack_ops(self):
        load = _pack('ComfyUI-Jeveration', '_quantizer_jeveration_pack')
        loader = load('jeveration.loader')
        from comfy.text_encoders import qwen35
        import comfy.ops
        tiny = qwen35.Qwen35Config(
            vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
            layer_types=qwen35._qwen35_layer_types(4), num_attention_heads=2, num_key_value_heads=1,
            head_dim=128, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=128, linear_value_head_dim=128)
        trunk = qwen35.Qwen35Transformer(tiny, dtype=torch.float32, ops=comfy.ops.disable_weight_init)
        state = {'lm.model.' + k: v for k, v in _random_state(trunk, 51).items()}
        generator = torch.Generator().manual_seed(52)
        heads = {'jev.z_in.weight': (256, 64), 'jev.code_wide.weight': (1024, 256),
                 'jev.head.blocks.0.qkv.weight': (768, 256), 'jev.head.blocks.0.proj.weight': (256, 256),
                 'jev.head.blocks.0.mlp.0.weight': (1024, 256), 'jev.head.blocks.0.mlp.2.weight': (256, 1024),
                 'jev.head.blocks.0.ada.weight': (1536, 256), 'jev.head.inp.weight': (256, 256)}
        state.update({name: torch.randn(shape, generator=generator) * .05 for name, shape in heads.items()})
        prompt = b'{"model":{"type":"BPE"}}'
        state['tokenizer.qwen_json'] = torch.tensor(list(prompt), dtype=torch.uint8)
        metadata = {'format': 'comfy-jeveration-v1', 'variant': 'bf16'}
        with tempfile.TemporaryDirectory() as directory:
            _, tensors, written, layers = _convert(self, state, directory, metadata=metadata,
                                                   format='int8-convrot')
        self.assertEqual(written.get('format'), 'comfy-jeveration-v1')
        self.assertTrue(torch.equal(tensors['tokenizer.qwen_json'], state['tokenizer.qwen_json']))
        expected = {'jev.head.blocks.0.qkv', 'jev.head.blocks.0.proj', 'jev.head.blocks.0.mlp.0',
                    'jev.head.blocks.0.mlp.2', 'lm.model.layers.0.linear_attn.in_proj_qkv',
                    'lm.model.layers.3.self_attn.q_proj', 'lm.model.layers.0.mlp.down_proj'}
        self.assertLessEqual(expected, set(layers))
        for kept in ('jev.z_in.weight', 'jev.head.blocks.0.ada.weight', 'jev.head.inp.weight',
                     'lm.model.embed_tokens.weight', 'lm.model.layers.0.linear_attn.in_proj_a.weight'):
            self.assertTrue(torch.equal(tensors[kept], state[kept]), kept)
        self.assertLessEqual({k.split('.')[0] for k in tensors}, {'lm', 'jev', 'tokenizer'})
        # The loader's own root assembly: pack build_ops, strict=False, only comfy_quant may be missing.
        tensors.pop('tokenizer.qwen_json')
        ops = loader.build_ops(tensors, torch.float32)
        root = torch.nn.Module()
        root.lm = torch.nn.Module()
        root.lm.model = qwen35.Qwen35Transformer(tiny, dtype=torch.float32, ops=ops)
        part = {k: v for k, v in tensors.items() if k.startswith('lm.model.')}
        missing, unexpected = root.load_state_dict(part, strict=False, assign=True)
        self.assertEqual([k for k in missing if not k.endswith('.comfy_quant')], [])
        self.assertEqual(unexpected, [])
        for name in ('lm.model.layers.0.linear_attn.in_proj_qkv', 'lm.model.layers.3.self_attn.o_proj',
                     'lm.model.layers.1.mlp.down_proj'):
            _assert_linear_matches(self, root.get_submodule(name), state[name + '.weight'])
        for name in ('jev.head.blocks.0.qkv', 'jev.head.blocks.0.mlp.2'):
            weight = state[name + '.weight']
            holder = torch.nn.Module()
            holder.lin = ops.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.float32)
            holder.load_state_dict({'lin.' + k[len(name) + 1:]: v for k, v in tensors.items()
                                    if k.startswith(name + '.')}, strict=False, assign=True)
            _assert_linear_matches(self, holder.lin, weight)

    def test_unlimited_svg_native_loader(self):
        load = _pack('ComfyUI-Unlimited-SVG', '_quantizer_svg_pack')
        svg_config = load('unlimited_svg.config')
        decoder = load('unlimited_svg.decoder')
        svg_loader = load('unlimited_svg.loader')
        from tokenizers import Tokenizer, models
        config = svg_config.UnlimitedSVGConfig(
            vocab_size=256, hidden_size=256, intermediate_size=512, moe_intermediate_size=128,
            moe_down_in_features=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=4, first_k_dense_replace=1, moe_layer_freq=1, n_routed_experts=4,
            n_shared_experts=2, num_experts_per_tok=2, max_position_embeddings=512,
            sam_img_size=64, sam_patch_size=16, sam_embed_dim=256, sam_depth=2, sam_num_heads=4,
            sam_mlp_ratio=4, sam_out_chans=64, sam_window_size=2, sam_global_attn_indexes=(1,),
            sam_downsample_channels=(128, 256), clip_hidden_size=256, clip_num_layers=2,
            clip_num_heads=4, clip_ffn_hidden_size=1024, clip_image_size=28, clip_patch_size=14,
            projector_input_dim=512)
        import comfy.ops
        pack_ops = decoder.build_unlimited_svg_ops({}, torch.float32, compute_mode='full_precision_mm')

        class source_ops(comfy.ops.disable_weight_init):  # materialized float source weights
            MoEExperts = pack_ops.MoEExperts
        state = {}
        for seed, module in enumerate((decoder.UnlimitedSVGForCausalLM(config, operations=source_ops),
                                       decoder.UnlimitedSVGVision(config, operations=source_ops))):
            state.update(_random_state(module, 61 + seed))
        banks = torch.Generator().manual_seed(63)  # 3D routed-expert banks: [E, 2I, H] and [E, H, I]
        state['model.layers.1.mlp.experts.gate_up_proj.weight'] = torch.randn(4, 256, 256, generator=banks) * .05
        state['model.layers.1.mlp.experts.down_proj.weight'] = torch.randn(4, 256, 128, generator=banks) * .05
        state['config_json'] = torch.tensor(list(json.dumps(config.to_dict()).encode()), dtype=torch.uint8)
        tokenizer = Tokenizer(models.WordLevel({'<s>': 0, '</s>': 1, '<pad>': 2, '<svg>': 3},
                                               unk_token='<pad>')).to_str()
        state['tokenizer_json'] = torch.tensor(list(tokenizer.encode()), dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as directory:
            output, tensors, _, layers = _convert(self, state, directory, format='int8-convrot')
            for kept in ('lm_head.weight', 'model.embed_tokens.weight', 'model.layers.1.mlp.gate.weight',
                         'model.layers.1.mlp.experts.gate_up_proj.weight',
                         'model.layers.1.mlp.experts.down_proj.weight', 'model.projector.layers.weight'):
                self.assertTrue(torch.equal(tensors[kept], state[kept]), kept)
            for name in ('model.layers.0.self_attn.qkv_proj', 'model.layers.1.mlp.shared_experts.gate_up_proj',
                         'model.sam_model.blocks.0.attn.qkv', 'model.vision_model.transformer.layers.0.mlp.fc1'):
                self.assertIn(name, layers)
            handle = svg_loader.load_unlimited_svg_model(str(output), compute_dtype=torch.float32,
                                                         moe_kernel='eager_dequant')
        roots = {'model.sam_model.': handle.vision, 'model.vision_model.': handle.vision}
        for name in ('model.layers.0.self_attn.qkv_proj', 'model.layers.1.mlp.shared_experts.down_proj',
                     'model.sam_model.blocks.0.attn.qkv', 'model.vision_model.transformer.layers.1.mlp.fc2'):
            root = next((r for prefix, r in roots.items() if name.startswith(prefix)), handle.model)
            module = root.get_submodule(name)
            _assert_linear_matches(self, module, state[name + '.weight'], state.get(name + '.bias'))


if __name__ == '__main__':
    unittest.main()
