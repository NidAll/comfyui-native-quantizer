"""Written files must match both their recorded hash and the source checkpoint."""
import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.support import isolated_module as setUpModule
from native_quantizer import api
from native_quantizer.checkpoint_io.writer import NativeSpool
from native_quantizer.errors import ValidationError
from native_quantizer.execution import native as native_engine
from native_quantizer.files import sha256_file, sha256_file_and_payload, sha256_safetensors_payload
from native_quantizer.formats import NATIVE_FORMATS
from native_quantizer.options import ConversionOptions
from native_quantizer.runtime.kitchen import _native_kitchen
from native_quantizer.validation import reference

QUANTIZED_NATIVE = ('int8', 'int8-convrot', 'int4-convrot', 'w4a4', 'fp8-e4m3', 'fp8-e5m2', 'nvfp4', 'mxfp8')


def tensor_spans(path):
    with open(path, 'rb') as file:
        length = struct.unpack('<Q', file.read(8))[0]
        header = json.loads(file.read(length))
    return {name: tuple(8 + length + offset for offset in entry['data_offsets'])
            for name, entry in header.items() if name != '__metadata__'}


class OutputIntegrityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.safetensors'
        generator = torch.Generator().manual_seed(3)
        save_file({'double_blocks.0.img_attn.qkv.weight': torch.randn(160, 256, generator=generator).bfloat16(),
                   'double_blocks.1.img_attn.qkv.weight': torch.randn(64, 256, generator=generator),
                   'img_in.weight': torch.randn(64, 64, generator=generator),
                   'steps': torch.tensor(7)}, str(self.source))

    def convert(self, fmt, **options):
        output = self.root / f'{fmt}.safetensors'
        output.unlink(missing_ok=True)
        request = ConversionOptions(**{**dict(
            model=str(self.source), output=str(output), architecture='flux', format=fmt, device='cpu',
            target_runtime='cpu', max_memory='64M', progress='off', log_level='error'), **options})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(api.convert(request), 0)
        return output

    # ---- recorded payload hash ----

    def test_one_flipped_bit_fails_verification_for_every_planned_format(self):
        for fmt in ('w4a8', 'w6a8', 'mixed'):
            output = self.convert(fmt)
            self.assertTrue(api.verify_output(str(output))['ok'])
            original = output.read_bytes()
            for name, (start, end) in tensor_spans(output).items():
                with self.subTest(fmt=fmt, tensor=name):
                    damaged = bytearray(original)
                    damaged[(start + end) // 2] ^= 1
                    output.write_bytes(damaged)
                    failed = {c['name'] for c in api.verify_output(str(output))['checks'] if not c['ok']}
                    self.assertIn('tensor-payload-hash', failed)

    def rewrite_metadata(self, path, change):
        with safe_open(str(path), framework='pt') as file:
            metadata = dict(file.metadata())
            tensors = {name: file.get_tensor(name) for name in file.keys()}
        change(metadata)
        save_file(tensors, str(path), metadata=metadata)

    def test_converter_output_without_a_recorded_hash_fails(self):
        output = self.convert('w4a8')

        def drop_hash(metadata):
            extension = json.loads(metadata['comfy_wxa8'])
            del extension['output']['tensor_data_sha256']
            metadata['comfy_wxa8'] = json.dumps(extension)
        self.rewrite_metadata(output, drop_hash)
        self.assertFalse(api.verify_output(str(output))['ok'])

    def test_file_from_another_writer_reports_that_no_hash_exists(self):
        output = self.convert('w4a8')
        self.rewrite_metadata(output, lambda metadata: metadata.pop('comfy_wxa8'))
        result = api.verify_output(str(output))
        self.assertTrue(result['ok'])
        self.assertIn('tensor-payload-hash-unrecorded', {c['name'] for c in result['checks']})

    def test_combined_digest_matches_the_separate_ones(self):
        output = self.convert('fp16')
        self.assertEqual(sha256_file_and_payload(str(output), chunk=1000),
                         (sha256_file(str(output)), sha256_safetensors_payload(str(output))))

    # ---- stored weights against the source ----

    def test_misplaced_rows_are_never_published(self):
        real = native_engine.tensor_to_bytes

        def rolled(tensor):
            return real(tensor.roll(1, 0) if tensor.ndim == 2 and tensor.shape[1] > 1 else tensor)
        for fmt in QUANTIZED_NATIVE:
            for validate in (False, True):
                with self.subTest(fmt=fmt, validate=validate):
                    with patch.object(native_engine, 'tensor_to_bytes', side_effect=rolled), \
                            self.assertRaisesRegex(ValidationError, 'stored weights decode to relL2'):
                        self.convert(fmt, validate=validate)
                    self.assertEqual([p.name for p in self.root.iterdir()], [self.source.name])

    def test_full_validation_compares_passthrough_and_cast_values(self):
        real = NativeSpool.append_chunks

        def damaged(spool, name, dtype, shape, chunks):
            data = bytearray(b''.join(bytes(c) for c in chunks))
            if name == 'img_in.weight':
                data[8] ^= 1
            return real(spool, name, dtype, shape, [bytes(data)])
        for fmt, options in (('int8', {}), ('int8', {'output_dtype': 'bf16'}), ('fp16', {})):
            with self.subTest(fmt=fmt, **options), patch.object(NativeSpool, 'append_chunks', damaged), \
                    self.assertRaisesRegex(ValidationError, 'img_in.weight: stored values differ'):
                self.convert(fmt, validate=True, **options)

    def test_report_states_how_much_was_decoded(self):
        report = self.root / 'report.json'
        for validate, mode in ((False, 'representative'), (True, 'full')):
            self.convert('nvfp4', validate=validate, report=str(report))
            check = json.loads(report.read_text())['validation']['reconstruction']
            self.assertEqual((check['mode'], check['decoded_layers'], check['quantized_layers']), (mode, 2, 2))
            self.assertEqual(check['compared_passthrough_tensors'], 2 if validate else 0)
            self.assertGreater(check['worst']['relative_l2'], 0)

    # ---- reference decoders ----

    def test_minifloat_tables_match_every_stored_byte(self):
        stored = torch.arange(256, dtype=torch.uint8)
        for dtype, bits in ((torch.float8_e4m3fn, (4, 3, 7, False)), (torch.float8_e5m2, (5, 2, 15, True))):
            torch.testing.assert_close(reference._minifloat_table(*bits), stored.view(dtype).float(),
                                       rtol=0, atol=0, equal_nan=True)

    def test_block_decoders_match_kitchen_across_gob_boundaries(self):
        generator = torch.Generator().manual_seed(5)
        for fmt, block in (('nvfp4', 16), ('mxfp8', 32)):
            kitchen = _native_kitchen(NATIVE_FORMATS[fmt])
            for n, k in ((block, block), (128, 4 * block), (160, 5 * block), (288, 9 * block)):
                with self.subTest(fmt=fmt, shape=(n, k)):
                    # Row and column magnitudes differ, so a misread scale changes the result.
                    w = (torch.randn(n, k, generator=generator)
                         * torch.linspace(.01, 9, n)[:, None] * torch.linspace(.1, 5, k))
                    q, params = kitchen.quantize(w)
                    stored = kitchen.state_dict_tensors(q, params)
                    expected = kitchen.dequantize(q, params).float()
                    scale = stored['_scale'].contiguous().view(torch.uint8)
                    parts = []
                    for r0 in range(0, n, 48):
                        rows = stored[''][r0:r0 + 48]
                        parts.append(reference.reference_decode_nvfp4(
                            rows, scale.view(torch.float8_e4m3fn), stored['_scale_2'], r0) if fmt == 'nvfp4'
                            else reference.reference_decode_mxfp8(rows, scale, r0))
                    torch.testing.assert_close(torch.cat(parts), expected, rtol=1e-6, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
