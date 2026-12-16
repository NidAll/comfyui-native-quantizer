"""Routing, variants and protected tensors for families added from ComfyUI and node packs.

Header fixtures follow the installed model sources and pack loaders; conversion
uses tiny synthetic tensors. Nothing here measures model quality.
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
from native_quantizer.errors import UnknownArchitectureError
from native_quantizer.options import ConversionOptions
import comfyui_native_quantizer as q
from tests.cpu.test_architecture_detection import headers
from tests.support import isolated_module as setUpModule

SHAPE_CHECKED = ('pan2', 'jeveration', 'unlimited_svg', 'llada_image', 'audio8')


def _detect(tensors, metadata=None):
    info = q._ckpt(list(tensors.items()))
    if metadata:
        info.metadata.update(metadata)
    return info, q.detect_architecture(info)


def _decisions(tensors):
    info, detection = _detect(tensors)
    return detection, {d.name: d.kind for d in q.classify_tensors(
        info, detection, q.FORMAT_MIXED, None, [], [], [], None, None)}


def _convert(directory, state, metadata=None, **options):
    source, output = Path(directory) / 'source.safetensors', Path(directory) / 'output.safetensors'
    save_file(state, str(source), metadata=metadata)
    with contextlib.redirect_stdout(io.StringIO()):
        status = api.convert(ConversionOptions(model=str(source), output=str(output), device='cpu',
            target_runtime='cpu', max_memory='16M', validate=True, progress='off', log_level='error',
            **options))
    return status, output


class NewFamilyTests(unittest.TestCase):
    def test_partial_signatures_and_malformed_shapes_refuse(self):
        optional = {'pan2': {'transformer_blocks.0.attn.norm_added_q.weight', 'context_refiner.0.attn.to_q.weight'},
                    'audio8': {'_assets.tokenizer_json'}}
        for family in SHAPE_CHECKED:
            fixture = headers()[family]
            for missing in set(fixture) - optional.get(family, set()):
                incomplete = {k: v for k, v in fixture.items() if k != missing}
                with self.subTest(family=family, missing=missing):
                    try:
                        detected = q.detect_architecture(q._ckpt(list(incomplete.items()))).architecture
                    except UnknownArchitectureError:
                        continue
                    self.assertNotEqual(detected, family)
        malformed = {
            'pan2': ('transformer_blocks.0.scale_shift_table_context', (1535,)),
            'jeveration': ('jev.head.blocks.0.qkv.weight', (767, 256)),
            'unlimited_svg': ('model.projector.layers.weight', (255, 256)),
            'llada_image': ('layers.0.attention.to_q.weight', (256, 255)),
            'audio8': ('model.fast_output.weight', (63, 128)),
        }
        for family, (name, shape) in malformed.items():
            with self.subTest(family=family, malformed=name):
                tensors = dict(headers()[family], **{name: shape})
                try:
                    detected = q.detect_architecture(q._ckpt(list(tensors.items()))).architecture
                except UnknownArchitectureError:
                    continue
                self.assertNotEqual(detected, family)

    def test_required_keys_are_required(self):
        required = {
            'pan2': ('x_embedder.weight', 'transformer_blocks.0.ff_context.net.0.proj.weight'),
            'jeveration': ('jev.z_in.weight', 'jev.code_wide.weight'),
            'unlimited_svg': ('lm_head.weight', 'model.layers.0.self_attn.qkv_proj.weight'),
            'llada_image': ('all_x_embedder.1-1.weight', 'sigvq_embedder.1.weight'),
            'audio8': ('model.fast_output.weight', 'model.layers.0.attention.wqkv.weight'),
        }
        for family, names in required.items():
            for name in names:
                with self.subTest(family=family, name=name):
                    tensors = {k: v for k, v in headers()[family].items() if k != name}
                    try:
                        detected = q.detect_architecture(q._ckpt(list(tensors.items()))).architecture
                    except UnknownArchitectureError:
                        continue
                    self.assertNotEqual(detected, family)

    def test_pan2_beats_lens_and_lens_is_unchanged(self):
        self.assertEqual(_detect(headers()['pan2'])[1].architecture, 'pan2')
        self.assertEqual(_detect(headers()['lens'])[1].architecture, 'lens')
        detection, kinds = _decisions(dict(headers()['pan2'], **{
            'transformer_blocks.0.attn.to_add_out.weight': (256, 256),
            'transformer_blocks.0.ff_context.net.2.weight': (256, 512),
            'context_refiner.0.ff.net.0.proj.weight': (2048, 256),
            'transformer_blocks.0.norm1.linear.weight': (1536, 256),
            'context_embedder.1.weight': (256, 128), 'proj_out.weight': (64, 256),
            'norm_out.linear.weight': (512, 256), 'time_embedder.linear_1.weight': (256, 256)}))
        self.assertEqual(detection.architecture, 'pan2')
        for name in ('transformer_blocks.0.attn.to_add_out.weight', 'transformer_blocks.0.ff_context.net.2.weight',
                     'transformer_blocks.0.attn.add_q_proj.weight'):
            self.assertEqual(kinds[name], q.DecisionKind.QUANTIZE, name)
        # The official INT8 file keeps the context refiner in BF16.
        for name in ('context_refiner.0.ff.net.0.proj.weight', 'context_refiner.0.attn.to_q.weight',
                     'transformer_blocks.0.norm1.linear.weight', 'context_embedder.1.weight', 'proj_out.weight',
                     'norm_out.linear.weight', 'time_embedder.linear_1.weight', 'x_embedder.weight',
                     'transformer_blocks.0.scale_shift_table_context'):
            self.assertNotEqual(kinds[name], q.DecisionKind.QUANTIZE, name)

    def test_comfy_class_additions(self):
        image = {'video_patch_proj.weight': (256, 64), 'condition_proj.weight': (256, 128),
                 'blocks.0.attn.qkv_proj.weight': (768, 256), 'final_layer.video_out.weight': (64, 256)}
        self.assertEqual(_detect(image)[1].architecture, 'minimax_h3')
        self.assertEqual(_detect(image)[1].confidence, 'high')
        self.assertEqual(q.get_family('MiniMaxH3Image').family, 'minimax_h3')
        self.assertEqual(q.get_family('WAN22_RelayVSR').family, 'wan')
        # Without the block layout only the older generic fallback applies (never high confidence).
        partial = {k: v for k, v in image.items() if k != 'blocks.0.attn.qkv_proj.weight'}
        self.assertNotEqual(_detect(partial)[1].confidence, 'high')

    def test_imagesr2_upstream_table_and_raw_variants(self):
        base = {k: v for k, v in headers()['kandinsky_imagesr2'].items()
                if k != 'visual_transformer_blocks.0.modulation_table'}
        table = dict(base, **{'visual_transformer_blocks.0.visual_modulation_table': (19, 1536),
                              'time_embed_table': (19, 128)})
        detection, kinds = _decisions(table)
        self.assertEqual(detection.architecture, 'kandinsky_imagesr2')
        self.assertEqual(detection.classifier_info['modulation'], 'table')
        for name in ('visual_transformer_blocks.0.visual_modulation_table', 'time_embed_table'):
            self.assertNotEqual(kinds[name], q.DecisionKind.QUANTIZE)
        raw = dict(base, **{'visual_transformer_blocks.0.visual_modulation.out_layer.weight': (2304, 128),
                            'time_embed_table': (19, 128)})
        self.assertEqual(_detect(raw)[1].classifier_info['modulation'], 'raw')
        for broken in (
                {k: v for k, v in table.items() if k != 'time_embed_table'},
                dict(table, **{'visual_transformer_blocks.0.visual_modulation_table': (18, 1536)}),
                dict(table, **{'visual_transformer_blocks.0.visual_modulation_table': (19, 1535)}),
                dict(raw, **{'time_embed_table': (19, 127)})):
            with self.assertRaises(UnknownArchitectureError):
                _detect(broken)

    def test_perception_backbone_policies(self):
        sam = {'detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight': (768, 256),
               'detector.backbone.vision_backbone.trunk.blocks.0.mlp.fc2.weight': (256, 1024),
               'detector.transformer.decoder.query_embed.weight': (200, 256),
               'detector.transformer.decoder.layers.0.linear1.weight': (2048, 256),
               'detector.backbone.language_backbone.encoder.layers.0.mlp.fc1.weight': (1024, 256),
               'tracker.sam_mask_decoder.transformer.layers.0.mlp.lin1.weight': (2048, 256)}
        detection, kinds = _decisions(sam)
        self.assertEqual(detection.architecture, 'sam3')
        self.assertEqual(detection.policy.runtime_status, 'experimental')
        quantized = {n for n, k in kinds.items() if k == q.DecisionKind.QUANTIZE}
        self.assertEqual(quantized, {'detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight',
                                     'detector.backbone.vision_backbone.trunk.blocks.0.mlp.fc2.weight'})
        self.assertEqual(q.get_family('sam31').quantize, q.get_family('sam3').quantize)
        da3 = {'model.backbone.embeddings.patch_embeddings.projection.weight': (384, 3, 14, 14),
               'model.backbone.encoder.layer.0.attention.attention.query.weight': (384, 384),
               'model.backbone.encoder.layer.0.mlp.fc1.weight': (1536, 384),
               'model.backbone.encoder.layer.0.mlp.weights_in.weight': (3072, 384),
               'model.head.projects.0.weight': (256, 384, 1, 1), 'model.cam_dec.fc1.weight': (512, 384),
               'model.backbone.encoder.layer.0.attention.q_norm.weight': (64,)}
        detection, kinds = _decisions(da3)
        self.assertEqual(detection.architecture, 'depth_anything3')
        quantized = {n for n, k in kinds.items() if k == q.DecisionKind.QUANTIZE}
        self.assertEqual(quantized, {'model.backbone.encoder.layer.0.attention.attention.query.weight',
                                     'model.backbone.encoder.layer.0.mlp.fc1.weight',
                                     'model.backbone.encoder.layer.0.mlp.weights_in.weight'})
        self.assertEqual(q.get_family('rt_detr_v4').runtime_status, 'unsupported')

    def test_pack_policies_keep_their_protected_tensors(self):
        cases = {
            'jeveration': ({'lm.model.layers.0.linear_attn.in_proj_qkv.weight': (1024, 256),
                            'jev.head.blocks.0.mlp.2.weight': (256, 1024)},
                           {'lm.model.layers.0.linear_attn.in_proj_a.weight': (32, 256),
                            'lm.visual.blocks.0.attn.qkv.weight': (768, 256),
                            'jev.dense_q_vis.weight': (256, 256), 'jev.head.blocks.0.ada.weight': (1536, 256),
                            'decoder.transformer.0.attn.in_proj.weight': (768, 256),
                            'clip_text.text_model.encoder.layers.0.mlp.fc1.weight': (1024, 256)}),
            'unlimited_svg': ({'model.layers.0.mlp.gate_up_proj.weight': (1024, 256),
                               'model.sam_model.blocks.0.mlp.lin2.weight': (256, 1024),
                               'model.layers.1.mlp.shared_experts.down_proj.weight': (256, 512)},
                              {'model.layers.1.mlp.experts.gate_up_proj.weight': (4, 512, 256),
                               'model.layers.1.mlp.gate.weight': (64, 256),
                               'model.embed_tokens.weight': (1024, 256)}),
            'llada_image': ({'noise_refiner.0.feed_forward.w3.weight': (512, 256),
                             'sigvq_refiner.0.attention.to_out.0.weight': (256, 256)},
                            {'layers.0.adaLN_modulation.0.weight': (1024, 256),
                             'semantic_embedder.1.weight': (256, 128), 't_embedder.mlp.0.weight': (256, 256)}),
            'audio8': ({'model.layers.0.feed_forward.w1.weight': (512, 256),
                        'model.layers.0.attention.wo.weight': (256, 256)},
                       {'model.fast_layers.0.attention.wqkv.weight': (256, 128),
                        'model.embeddings.weight': (1024, 256), 'codec.decoder.0.weight': (256, 256)}),
        }
        for family, (targets, protected) in cases.items():
            with self.subTest(family=family):
                detection, kinds = _decisions(dict(headers()[family], **targets, **protected))
                self.assertEqual(detection.architecture, family)
                for name in targets:
                    self.assertEqual(kinds[name], q.DecisionKind.QUANTIZE, name)
                for name in protected:
                    self.assertNotEqual(kinds[name], q.DecisionKind.QUANTIZE, name)

    def test_detection_only_packs_refuse_conversion(self):
        for family in ('zonos3', 'qwen3_tts'):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                self.assertEqual(q.get_family(family).quantize, ())
                state = {name: torch.zeros(shape) for name, shape in headers()[family].items()}
                with self.assertRaises(q.UnsupportedArchitectureError):
                    _convert(directory, state, format='int8')

    def test_pack_conversions_preserve_boundaries_and_inline_transport(self):
        torch.set_num_threads(2)
        for family in SHAPE_CHECKED:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                generator = torch.Generator().manual_seed(71)
                state = {name: (torch.randn(shape, generator=generator) * .05 if len(shape) > 1
                                else torch.ones(shape)) for name, shape in headers()[family].items()}
                if family == 'audio8':
                    state['_assets.tokenizer_json'] = torch.arange(16, dtype=torch.uint8)
                status, output = _convert(directory, state, metadata={'source_note': 'kept'},
                                          format='int8-convrot')
                self.assertEqual(status, 0)
                self.assertTrue(api.verify_output(str(output))['ok'])
                layers = q.read_quant_metadata(str(output))['layers']
                self.assertTrue(layers)
                with safe_open(str(output), framework='pt') as result:
                    names = set(result.keys())
                    self.assertEqual(result.metadata().get('source_note'), 'kept')
                    for name, value in state.items():
                        if name.removesuffix('.weight') not in layers:
                            self.assertTrue(torch.equal(value, result.get_tensor(name)), name)
                inline = family != 'pan2'
                self.assertEqual(all(f'{layer}.comfy_quant' in names for layer in layers), inline)


if __name__ == '__main__':
    unittest.main()
