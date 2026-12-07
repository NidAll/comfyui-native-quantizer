"""Block-aligned tensor payloads in every safetensors writer."""
import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.support import isolated_module as setUpModule, load_comfy_cpu
from native_quantizer import api
from native_quantizer.checkpoint_io.writer import (
    LEGACY_PAYLOAD_ALIGNMENT,
    PAYLOAD_ALIGNMENT,
    SafetensorsStreamWriter,
    encode_safetensors_header,
    republish_with_metadata,
)
from native_quantizer.files import sha256_safetensors_payload
from native_quantizer.options import ConversionOptions


def payload_start(path):
    with open(path, 'rb') as file:
        return 8 + struct.unpack('<Q', file.read(8))[0]


class PayloadAlignmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.safetensors'
        generator = torch.Generator().manual_seed(11)
        weights = {f'double_blocks.{i}.img_attn.qkv.weight':
                   torch.randn(64, 256, generator=generator).bfloat16() for i in range(3)}
        weights['img_in.weight'] = torch.randn(64, 64, generator=generator).bfloat16()
        weights['double_blocks.0.img_attn.norm.key_norm.weight'] = torch.ones(64).bfloat16()
        save_file(weights, str(self.source))
        self.weights = weights

    def convert(self, fmt, name):
        output = self.root / name
        options = ConversionOptions(model=str(self.source), output=str(output), architecture='flux',
                                    format=fmt, device='cpu', target_runtime='cpu', max_memory='32M',
                                    validate=True, progress='off', log_level='error')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(api.convert(options), 0)
        return output

    def assert_aligned_and_loadable(self, path):
        self.assertEqual(payload_start(path) % PAYLOAD_ALIGNMENT, 0)
        with safe_open(str(path), framework='pt') as file:
            for name, tensor in self.weights.items():
                if name in file.keys() and file.get_slice(name).get_dtype() == 'BF16':
                    self.assertTrue(torch.equal(file.get_tensor(name), tensor))
        self.assertTrue(api.verify_output(str(path))['ok'])

    def test_native_and_planned_outputs_start_payload_on_a_block(self):
        for fmt in ('int8-convrot', 'fp8-e4m3', 'w4a8'):
            with self.subTest(fmt=fmt):
                self.assert_aligned_and_loadable(self.convert(fmt, f'{fmt}.safetensors'))

    def test_header_padding_is_json_whitespace_only(self):
        prefixed = encode_safetensors_header({'a': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}},
                                             'too large')
        length = struct.unpack('<Q', prefixed[:8])[0]
        self.assertEqual(len(prefixed), 8 + length)
        self.assertEqual(len(prefixed) % PAYLOAD_ALIGNMENT, 0)
        text = prefixed[8:].decode()
        self.assertEqual(text.rstrip(' '), json.dumps(json.loads(text), sort_keys=True, separators=(',', ':')))

    def test_republish_keeps_payload_bytes_and_aligns(self):
        output = self.convert('int8-convrot', 'out.safetensors')
        from native_quantizer.checkpoint_io.reader import RawSafetensorsFile
        with RawSafetensorsFile(str(output)) as raw:
            metadata = dict(raw.metadata)
            spans = sorted((raw.get(n)[2], n, raw.get(n)) for n in raw.entries)
        planned = [{'name': n, 'dtype': dtype, 'shape': tuple(shape), 'nbytes': end - start}
                   for _, n, (dtype, shape, start, end) in spans]
        copy = self.root / 'copy.safetensors'
        republish_with_metadata(str(output), str(copy), {**metadata, 'note': 'x'}, planned)
        self.assertEqual(payload_start(copy) % PAYLOAD_ALIGNMENT, 0)
        self.assertEqual(sha256_safetensors_payload(str(copy)), sha256_safetensors_payload(str(output)))

    def test_legacy_staged_temp_resumes_with_its_original_offsets(self):
        entries = [{'name': 'a', 'dtype': torch.float32, 'shape': (3,), 'nbytes': 12},
                   {'name': 'b', 'dtype': torch.uint8, 'shape': (5,), 'nbytes': 5}]
        path = self.root / 'staged.tmp'
        fresh = SafetensorsStreamWriter(str(path), entries)
        self.assertEqual(fresh.offset_for('a') % PAYLOAD_ALIGNMENT, 0)
        legacy = encode_safetensors_header(fresh._header_json, 'too large', LEGACY_PAYLOAD_ALIGNMENT)
        path.write_bytes(legacy + b'\x01' * 17)
        resumed = SafetensorsStreamWriter(str(path), entries, resume_offsets={'a': len(legacy)},
                                          resume_mode=True)
        resumed.open()
        self.addCleanup(resumed.close)
        self.assertEqual(resumed.offset_for('a'), len(legacy))
        self.assertEqual(resumed.offset_for('b'), len(legacy) + 12)
        resumed.write_tensor_bytes('a', b'')
        resumed.write_tensor_bytes('b', b'\x02' * 5)
        resumed.close()
        self.assertEqual(path.read_bytes(), legacy + b'\x01' * 12 + b'\x02' * 5)

    def test_unrelated_staged_temp_is_still_rejected(self):
        entries = [{'name': 'a', 'dtype': torch.float32, 'shape': (3,), 'nbytes': 12}]
        path = self.root / 'staged.tmp'
        path.write_bytes(b'\x00' * 64)
        writer = SafetensorsStreamWriter(str(path), entries, resume_mode=True)
        with self.assertRaisesRegex(Exception, 'does not match the conversion plan'):
            writer.open()
        self.assertEqual(path.read_bytes(), b'\x00' * 64)

    def test_comfyui_loader_reads_padded_output(self):
        _, utils = load_comfy_cpu()
        output = self.convert('int8-convrot', 'consumer.safetensors')
        state = utils.load_torch_file(str(output))
        self.assertTrue(torch.equal(state['img_in.weight'], self.weights['img_in.weight']))


if __name__ == '__main__':
    unittest.main()
