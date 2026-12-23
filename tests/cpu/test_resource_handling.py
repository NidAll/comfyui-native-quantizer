"""Disk, memory, interruption and input-layout handling around a conversion."""
import contextlib
import errno
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.support import isolated_module as setUpModule
from native_quantizer import api, application, files
from native_quantizer.calibration_capture import CalibrationCapture
from native_quantizer.checkpoint_io.reader import _resolve_under, discover_checkpoint
from native_quantizer.checkpoint_io.writer import NativeSpool, republish_with_metadata, rewrite_metadata_in_place
from native_quantizer.cli.entrypoint import entrypoint
from native_quantizer.errors import InputError, OutputError, PolicyError, ResourceLimitError, UsageError
from native_quantizer.execution import mixed as planned_engine
from native_quantizer.files import _publish_output, check_publish_directory, publish_new_file, sha256_safetensors_payload
from native_quantizer.options import ConversionOptions

REPOSITORY = Path(__file__).resolve().parents[2]
NO_LINKS = OSError(errno.EPERM, 'Operation not permitted')


class ResourceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.safetensors'
        generator = torch.Generator().manual_seed(9)
        self.weights = {f'double_blocks.{i}.img_attn.qkv.weight': torch.randn(96, 256, generator=generator).bfloat16()
                        for i in range(6)}
        save_file(self.weights, str(self.source))

    def options(self, fmt, **changes):
        return ConversionOptions(**{**dict(
            model=str(self.source), output=str(self.root / f'{fmt}.safetensors'), architecture='flux', format=fmt,
            device='cpu', target_runtime='cpu', max_memory='64M', progress='off', log_level='error'), **changes})

    def convert(self, fmt, **changes):
        options = self.options(fmt, **changes)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(api.convert(options), 0)
        return Path(options.output)

    def leftovers(self):
        return sorted(p.name for p in self.root.iterdir() if p != self.source)


class PublicationTests(ResourceTests):
    def test_conversions_publish_where_hard_links_are_unsupported(self):
        with patch.object(files.os, 'link', side_effect=NO_LINKS):
            for fmt in ('int8', 'w4a8'):
                for overwrite in (False, True):
                    output = self.convert(fmt, overwrite=overwrite)
                    self.assertTrue(api.verify_output(str(output))['ok'])
                    output.unlink()
        self.assertEqual(self.leftovers(), [])

    def test_fallback_never_replaces_an_existing_file(self):
        finished, taken = self.root / 'finished', self.root / 'taken'
        finished.write_bytes(b'new')
        taken.write_bytes(b'theirs')
        with patch.object(files.os, 'link', side_effect=NO_LINKS):
            with self.assertRaises(FileExistsError):
                publish_new_file(str(finished), str(taken))
            with self.assertRaisesRegex(OutputError, 'created concurrently'):
                _publish_output(str(finished), str(taken), overwrite=False, expected_identity=None)
        self.assertEqual((finished.read_bytes(), taken.read_bytes()), (b'new', b'theirs'))

    @unittest.skipIf(os.name == 'nt', 'Windows renames directly')
    def test_failed_fallback_rename_leaves_no_empty_output(self):
        finished = self.root / 'finished'
        finished.write_bytes(b'new')
        with patch.object(files.os, 'link', side_effect=NO_LINKS), \
                patch.object(files.os, 'replace', side_effect=OSError(errno.EIO, 'I/O error')), \
                self.assertRaises(OSError):
            publish_new_file(str(finished), str(self.root / 'out'))
        self.assertEqual(self.leftovers(), ['finished'])

    def test_calibration_capture_saves_without_hard_links(self):
        module = torch.nn.Linear(4, 2)
        with CalibrationCapture({'layer.weight': module}) as capture:
            module(torch.ones(3, 4))
        path = self.root / 'calibration.npz'
        with patch.object(files.os, 'link', side_effect=NO_LINKS):
            capture.save(path)
            saved = path.read_bytes()
            with self.assertRaises(FileExistsError):
                capture.save(path)
        self.assertEqual(path.read_bytes(), saved)
        self.assertEqual(self.leftovers(), ['calibration.npz'])

    def test_unusable_output_folder_fails_before_encoding(self):
        with patch.object(files.os, 'replace', side_effect=OSError(errno.EACCES, 'denied')), \
                self.assertRaisesRegex(OutputError, 'does not allow renaming'):
            check_publish_directory(str(self.root))
        for fmt, module in (('int8', 'native_quantizer.execution.native'), ('w4a8', 'native_quantizer.application')):
            with self.subTest(fmt=fmt), patch(f'{module}.check_publish_directory', side_effect=OutputError('unusable')), \
                    self.assertRaisesRegex(OutputError, 'unusable'):
                self.convert(fmt)
        self.assertEqual(self.leftovers(), [])

    def test_header_larger_than_its_reserved_room_keeps_the_payload(self):
        folder = self.root / 'spool'
        folder.mkdir()
        spool = NativeSpool(str(folder), 100)
        data = torch.arange(3000, dtype=torch.float32)
        spool.append_chunks('a', torch.float32, (3000,), [data.numpy().tobytes()])
        path = folder / 'candidate.safetensors'
        spool.publish_candidate(str(path), {'note': 'x' * 9000})
        with safe_open(str(path), framework='pt') as file:
            self.assertTrue(torch.equal(file.get_tensor('a'), data))
        self.assertEqual(sha256_safetensors_payload(str(path)), spool.digest.hexdigest())
        self.assertEqual([p.name for p in folder.iterdir()], ['candidate.safetensors'])

    def test_rejected_layer_leaves_no_bytes_behind(self):
        names = list(self.weights)
        spiky = torch.randn(96, 256, generator=torch.Generator().manual_seed(1)) * .07
        spiky[:, 7] = 10.  # one value per row stretches the INT8 range
        self.weights[names[2]] = spiky.bfloat16()
        save_file(self.weights, str(self.source))
        output = self.convert('int8', error_threshold=.02)
        with safe_open(str(output), framework='pt') as file:
            kept = [n for n in names if file.get_tensor(n).dtype == torch.bfloat16]
            for name in kept:
                self.assertTrue(torch.equal(file.get_tensor(name), self.weights[name]))
        self.assertEqual(kept, [names[2]])
        self.assertTrue(api.verify_output(str(output))['ok'])

    def test_metadata_in_place_matches_a_full_rewrite(self):
        entries = [{'name': 'a', 'dtype': torch.float32, 'shape': (3000,), 'nbytes': 12000}]
        source = self.root / 'plain.safetensors'
        save_file({'a': torch.arange(3000.)}, str(source))
        in_place, rewritten = self.root / 'in-place', self.root / 'rewritten'
        republish_with_metadata(str(source), str(in_place), {'state': 'pending'}, entries, spare=8000)
        final = {'state': 'final', 'record': 'y' * 7000}
        self.assertTrue(rewrite_metadata_in_place(str(in_place), final, entries))
        republish_with_metadata(str(source), str(rewritten), final, entries)
        for path in (in_place, rewritten):
            with safe_open(str(path), framework='pt') as file:
                self.assertEqual(file.metadata(), final)
                self.assertTrue(torch.equal(file.get_tensor('a'), torch.arange(3000.)))
        self.assertEqual(sha256_safetensors_payload(str(in_place)), sha256_safetensors_payload(str(rewritten)))
        before = in_place.read_bytes()
        self.assertFalse(rewrite_metadata_in_place(str(in_place), {'record': 'z' * 20000}, entries))
        self.assertEqual(in_place.read_bytes(), before)

    def test_leftovers_of_a_killed_run_are_reported_and_kept(self):
        folder = self.root / '.comfy-quant-old'
        folder.mkdir()
        (folder / 'spool.safetensors').write_bytes(b'x' * 100)
        with patch('native_quantizer.execution.native.log') as log:
            self.convert('int8')
        self.assertEqual([str(call.args[1]) for call in log().warning.call_args_list], [str(folder)])
        self.assertTrue((folder / 'spool.safetensors').exists())

    def test_native_payload_is_written_once(self):
        written = []
        real = files.copy_file_bytes
        with patch('native_quantizer.checkpoint_io.writer.copy_file_bytes',
                   side_effect=lambda *a: (written.append(a[2]), real(*a))):
            for fmt in ('int8-convrot', 'nvfp4', 'fp16'):
                self.convert(fmt)
            self.assertEqual(written, [])
            self.convert('w4a8')
            self.assertEqual(len(written), 1)


class BudgetTests(ResourceTests):
    def test_block_format_budget_fails_during_planning(self):
        for fmt in ('nvfp4', 'mxfp8'):
            for dry_run in (True, False):
                with self.subTest(fmt=fmt, dry_run=dry_run), \
                        self.assertRaisesRegex(UsageError, r'whole-layer budget.*6 of 6 layers.*--max-memory 3M'):
                    self.convert(fmt, max_memory='2M', dry_run=dry_run)
        self.convert('nvfp4', max_memory='3M')

    def test_block_format_budget_ignores_source_precision(self):
        save_file({name: w.float() for name, w in self.weights.items()}, str(self.source))
        self.convert('nvfp4', max_memory='3M')

    def test_row_budgets_fail_during_dry_run(self):
        with self.assertRaisesRegex(UsageError, 'butterfly'):
            self.convert('int8-convrot', max_memory='200K', dry_run=True)
        with self.assertRaisesRegex(PolicyError, 'at least 32'):
            self.convert('w4a8', max_memory='1M', dry_run=True)

    def test_disk_requirement_follows_the_planned_output(self):
        size = self.source.stat().st_size
        usage = type('Usage', (), {})

        def free(amount):
            result = usage()
            result.free = amount
            return patch.object(files.shutil, 'disk_usage', return_value=result)
        # Tiny models are dominated by the fixed allowance for headers and rounding.
        with free(size + (5 << 20)):
            self.convert('int8')
        with free(size), self.assertRaisesRegex(OutputError, 'insufficient disk space'):
            self.convert('fp8-e4m3')
        with free(size), self.assertRaisesRegex(OutputError, 'insufficient disk space'):
            self.convert('w4a8')
        self.assertEqual(self.leftovers(), ['int8.safetensors'])

    def test_disk_estimate_bounds_the_real_output(self):
        for fmt in ('int8', 'nvfp4', 'mxfp8', 'fp8-e4m3', 'fp16'):
            with patch('native_quantizer.execution.native.check_free_space') as check:
                output = self.convert(fmt)
            self.assertGreaterEqual(check.call_args.args[1], output.stat().st_size)


class InterruptionTests(ResourceTests):
    def interrupted(self, error, after=3, **changes):
        """Run a W4A8 conversion that raises ``error`` once ``after`` layers are written."""
        real, calls = planned_engine.ConversionEngine._write_quantized, []

        def write(engine, *args):
            if len(calls) == after:
                raise error
            calls.append(1)
            return real(engine, *args)
        with patch.object(planned_engine.ConversionEngine, '_write_quantized', write), \
                contextlib.redirect_stdout(io.StringIO()):
            api.convert(self.options('w4a8', **changes))

    def journal(self):
        return json.loads((self.root / 'w4a8.safetensors.state.json').read_text())

    def layers_written(self, **changes):
        real, calls = planned_engine.ConversionEngine._write_quantized, []

        def write(engine, *args):
            calls.append(1)
            return real(engine, *args)
        with patch.object(planned_engine.ConversionEngine, '_write_quantized', write):
            self.convert('w4a8', resume=True, **changes)
        return len(calls)

    def test_interrupt_keeps_every_finished_layer(self):
        expected = sha256_safetensors_payload(str(self.convert('w4a8')))
        (self.root / 'w4a8.safetensors').unlink()
        with self.assertRaises(KeyboardInterrupt):
            self.interrupted(KeyboardInterrupt())
        self.assertEqual(len([n for n in self.journal()['entries'] if n.endswith('.weight')]), 3)
        self.assertEqual(self.layers_written(), 3)
        self.assertEqual(sha256_safetensors_payload(str(self.root / 'w4a8.safetensors')), expected)

    def test_slow_layers_are_journaled_on_time(self):
        with patch.object(planned_engine, 'JOURNAL_INTERVAL_SECONDS', 0), \
                patch.object(planned_engine.ConversionEngine, 'save_state', autospec=True,
                             side_effect=planned_engine.ConversionEngine.save_state) as save:
            self.convert('w4a8')
        self.assertGreaterEqual(save.call_count, len(self.weights))

    def test_out_of_memory_saves_the_journal_and_names_a_smaller_budget(self):
        for error in (torch.cuda.OutOfMemoryError('CUDA out of memory.'), MemoryError(),
                      RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 9 bytes")):
            with self.subTest(error=type(error).__name__):
                with self.assertRaisesRegex(ResourceLimitError, r'--max-memory 32M.*--resume --allow-budget-change'):
                    self.interrupted(error)
                self.assertEqual(self.layers_written(), 3)
                (self.root / 'w4a8.safetensors').unlink()

    def test_other_runtime_errors_are_not_reported_as_memory(self):
        with self.assertRaisesRegex(RuntimeError, 'shape mismatch'):
            self.interrupted(RuntimeError('shape mismatch'))

    def test_native_out_of_memory_is_a_clear_error(self):
        with patch('native_quantizer.execution.native._native_encode', side_effect=MemoryError()), \
                self.assertRaisesRegex(ResourceLimitError, 'retry with --max-memory 32M'):
            self.convert('int8')
        self.assertEqual(self.leftovers(), [])

    def test_budget_change_needs_the_explicit_option(self):
        with self.assertRaises(KeyboardInterrupt):
            self.interrupted(KeyboardInterrupt())
        state = self.root / 'w4a8.safetensors.state.json'
        before = state.read_bytes()
        with self.assertRaisesRegex(OutputError, '--allow-budget-change'):
            self.convert('w4a8', resume=True, max_memory='32M')
        with self.assertRaisesRegex(OutputError, 'does not match the current conversion parameters'):
            self.convert('w4a8', resume=True, max_memory='32M', allow_budget_change=True, seed=4)
        self.assertEqual(state.read_bytes(), before)
        with self.assertRaisesRegex(UsageError, 'applies to --resume'):
            self.convert('w4a8', allow_budget_change=True)

    def test_budget_change_continues_and_is_recorded(self):
        with self.assertRaises(KeyboardInterrupt):
            self.interrupted(KeyboardInterrupt())
        self.assertEqual(self.layers_written(max_memory='32M', allow_budget_change=True), 3)
        output = self.root / 'w4a8.safetensors'
        self.assertTrue(api.verify_output(str(output))['ok'])
        with safe_open(str(output), framework='pt') as file:
            self.assertIn('resumed under another memory budget: 64.00 MiB, then 32.00 MiB',
                          file.metadata()['comfy_wxa8'])

    def test_journal_without_a_recorded_budget_stays_strict(self):
        with self.assertRaises(KeyboardInterrupt):
            self.interrupted(KeyboardInterrupt())
        state = self.root / 'w4a8.safetensors.state.json'
        data = self.journal()
        del data['max_memory']
        state.write_text(json.dumps(data))
        with self.assertRaisesRegex(OutputError, 'does not match the current conversion parameters'):
            self.convert('w4a8', resume=True, max_memory='32M', allow_budget_change=True)
        self.assertEqual(self.layers_written(), 3)


class EntrypointTests(ResourceTests):
    def run_cli(self, error):
        events = self.root / 'events.jsonl'
        argv = [str(self.source), '--output', str(self.root / 'out.safetensors'), '--format', 'int8', '--architecture', 'flux',
                '--device', 'cpu', '--events-jsonl', str(events), '--overwrite']
        with patch.object(application, 'convert_native', side_effect=error), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as stderr:
            try:
                code = entrypoint(argv)
            except RuntimeError as exc:
                code = exc
        return code, stderr.getvalue(), json.loads(events.read_text().splitlines()[-1])

    def test_out_of_memory_exits_cleanly_with_a_completion_event(self):
        code, stderr, event = self.run_cli(torch.cuda.OutOfMemoryError('CUDA out of memory.'))
        self.assertEqual(code, 1)
        self.assertIn('retry with --max-memory', stderr)
        self.assertNotIn('Traceback', stderr)
        self.assertEqual((event['type'], event['ok']), ('completion', False))

    def test_unexpected_errors_keep_their_traceback_and_emit_completion(self):
        code, _, event = self.run_cli(RuntimeError('driver failure'))
        self.assertIsInstance(code, RuntimeError)
        self.assertEqual((event['type'], event['error']), ('completion', 'RuntimeError: driver failure'))

    @unittest.skipIf(os.name == 'nt', 'POSIX signals')
    def test_termination_signal_cleans_up_and_keeps_the_journal(self):
        # The engine pauses after its third layer, so the signal always lands mid-conversion.
        script = f'''
import sys, time
sys.path.insert(0, {str(REPOSITORY)!r})
from native_quantizer.cli.entrypoint import entrypoint
from native_quantizer.execution import mixed, native
real, real_native, calls = mixed.ConversionEngine._write_quantized, native._quantize_native_layer, []
def pause():
    if len(calls) == 3:
        print('READY', flush=True); time.sleep(60)
    calls.append(1)
def write(*args): pause(); return real(*args)
def encode(*args): pause(); return real_native(*args)
mixed.ConversionEngine._write_quantized = write
native._quantize_native_layer = encode
raise SystemExit(entrypoint(sys.argv[1:]))
'''
        for fmt in ('int8', 'w4a8'):
            with self.subTest(fmt=fmt):
                output = self.root / f'{fmt}.safetensors'
                process = subprocess.Popen(
                    [sys.executable, '-c', script, str(self.source), '--output', str(output), '--format', fmt,
                     '--device', 'cpu', '--architecture', 'flux', '--target-runtime', 'cpu'],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                self.addCleanup(process.stdout.close)
                deadline = time.monotonic() + 50
                while 'READY' not in process.stdout.readline():
                    self.assertLess(time.monotonic(), deadline)
                process.send_signal(signal.SIGTERM)
                self.assertEqual(process.wait(timeout=30), 128 + signal.SIGTERM)
                self.assertFalse(output.exists())
                if fmt == 'int8':
                    self.assertEqual(self.leftovers(), [])
                else:
                    state = json.loads(Path(f'{output}.state.json').read_text())
                    self.assertEqual(len([n for n in state['entries'] if n.endswith('.weight')]), 3)


@unittest.skipIf(os.name == 'nt', 'symlinks need extra rights on Windows')
class HubCacheTests(ResourceTests):
    def hub_snapshot(self):
        repository = self.root / 'hub' / 'models--owner--model'
        blobs, snapshot = repository / 'blobs', repository / 'snapshots' / ('a' * 40) / 'transformer'
        blobs.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        names = sorted(self.weights)
        weight_map = {}
        for index, part in enumerate((names[:3], names[3:])):
            blob = blobs / (str(index) * 64)
            save_file({n: self.weights[n] for n in part}, str(blob))
            shard = f'model-{index}.safetensors'
            (snapshot / shard).symlink_to(os.path.relpath(blob, snapshot))
            weight_map.update(dict.fromkeys(part, shard))
        index_blob = blobs / ('f' * 40)
        index_blob.write_text(json.dumps({'weight_map': weight_map}))
        (snapshot / 'model.safetensors.index.json').symlink_to(os.path.relpath(index_blob, snapshot))
        return repository, snapshot

    def test_sharded_cache_snapshot_converts(self):
        _, snapshot = self.hub_snapshot()
        single = sha256_safetensors_payload(str(self.convert('int8')))
        for model in (snapshot, snapshot / 'model.safetensors.index.json'):
            with self.subTest(model=model.name):
                self.assertEqual({t.name for t in discover_checkpoint(str(model)).tensors}, set(self.weights))
                output = self.convert('int8', model=str(model), output=str(self.root / 'sharded.safetensors'),
                                      overwrite=True)
                self.assertEqual(sha256_safetensors_payload(str(output)), single)

    def test_links_elsewhere_are_still_refused(self):
        repository, snapshot = self.hub_snapshot()
        other = self.root / 'hub' / 'models--owner--other' / 'blobs'
        nested = repository / 'blobs' / 'nested'
        for folder in (other, nested):
            folder.mkdir(parents=True)
            save_file({'x': torch.ones(1)}, str(folder / 'x'))
        for name, target in (('other', other / 'x'), ('nested', nested / 'x'), ('source', self.source)):
            (snapshot / name).symlink_to(target)
            with self.subTest(link=name), self.assertRaisesRegex(InputError, 'escapes model directory'):
                _resolve_under(snapshot, name)
        # Naming the blob directly, instead of through the snapshot, is not the cache layout.
        with self.assertRaisesRegex(InputError, 'escapes model directory'):
            _resolve_under(snapshot, '../../../blobs/' + '0' * 64)
        plain = self.root / 'plain'
        plain.mkdir()
        (plain / 'shard').symlink_to(repository / 'blobs' / ('0' * 64))
        with self.assertRaisesRegex(InputError, 'escapes model directory'):
            _resolve_under(plain, 'shard')


del ResourceTests  # the shared fixture has no tests of its own


if __name__ == '__main__':
    unittest.main()
