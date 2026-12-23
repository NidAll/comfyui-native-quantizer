"""Row screening in the mixed planner: same plans, no layer past its gate."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from tests.support import isolated_module as setUpModule
from native_quantizer import api
from native_quantizer.files import sha256_safetensors_payload
from native_quantizer.options import ConversionOptions
from native_quantizer.planning import mixed, screening
from native_quantizer.planning.screening import SCREEN_ROWS, screen_candidate

ROWS = 1536


def fixture_layers():
    """Layers whose rows differ in scale, shape and difficulty."""
    generator = torch.Generator().manual_seed(21)

    def noise(scale=1.):
        return torch.randn(ROWS, 256, generator=generator) * scale
    spiky = noise(.01)
    spiky[torch.arange(ROWS), torch.randint(0, 256, (ROWS,), generator=generator)] = 3.
    outlier_rows = noise(.01)
    outlier_rows[::97] = noise(2.)[::97]
    hard_minority = noise()
    hard_minority[::5] = spiky[::5] * 5
    return {
        'gaussian': noise(), 'rows of mixed scale': noise() * torch.logspace(-3, 1, ROWS)[:, None],
        'outlier rows': outlier_rows, 'spiky': spiky, 'hard minority': hard_minority,
        'one dominant row': torch.cat((noise(1e-3)[1:], noise(50.)[:1])),
        'heavy tailed': noise().pow(3), 'uniform': torch.rand(ROWS, 256, generator=generator) - .5,
    }


class PlanCase(unittest.TestCase):
    """Shared with the CUDA suite; holds no tests itself."""

    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.safetensors'
        self.layers = fixture_layers()
        save_file({f'double_blocks.{i}.img_attn.qkv.weight': w.bfloat16().contiguous()
                   for i, w in enumerate(self.layers.values())}, str(self.source))

    def plan(self, name, **changes):
        output = self.root / f'{name}.safetensors'
        options = ConversionOptions(**{**dict(
            model=str(self.source), output=str(output), architecture='flux', format='mixed', device='cpu',
            target_runtime='cpu', max_memory='256M', progress='off', log_level='error', max_bf16_fraction=1.,
            global_error_gate=1., report=str(self.root / name)), **changes})
        rejected = []

        def record(*args, **kwargs):
            rejected.append(screen_candidate(*args, **kwargs))
            return rejected[-1]
        with patch.object(mixed, 'screen_candidate', record), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(api.convert(options), 0)
        plan = json.loads((self.root / f'{name}.json').read_text())['mixed_plan']
        return sha256_safetensors_payload(str(output)), sum(r is not None for r in rejected), plan

    def assert_same_plan(self, name, **changes):
        payload, rejected, plan = self.plan(name, **changes)
        with patch.object(screening, 'SCREEN_ROWS', ROWS):  # too few rows left to sample from
            full_payload, none_rejected, full_plan = self.plan(name + '-full', **changes)
        self.assertGreater(rejected, 0)
        self.assertEqual(none_rejected, 0)
        self.assertEqual(payload, full_payload)
        for layer, candidates in plan['candidates'].items():
            for fmt, candidate in candidates.items():
                exact = full_plan['candidates'][layer][fmt]
                if candidate.get('error_estimated_from_rows'):
                    self.assertGreater(exact['weight_rel_l2'], plan['layer_gate'])
                else:
                    self.assertEqual(candidate, exact)


class PlanTests(PlanCase):
    def test_chunked_evaluation_matches_too(self):
        with patch.object(mixed, '_quant_work_bytes', return_value=1 << 40):
            self.assert_same_plan('chunked', profile='conservative', max_memory='32M')

    def test_plans_and_payloads_match_full_evaluation(self):
        cases = {
            'balanced': dict(profile='balanced'), 'conservative': dict(profile='conservative'),
            'throughput': dict(profile='throughput'),
            'fitted': dict(profile='conservative', codebook_mode='fit'),
            'w6a8': dict(profile='conservative', enable_w6a8=True),
            'optimized': dict(profile='conservative', optimizer='mse', mse_steps=3, mse_iterations=1),
        }
        for name, changes in cases.items():
            with self.subTest(case=name):
                self.assert_same_plan(name, **changes)

    def test_report_marks_estimates_above_the_gate(self):
        _, rejected, plan = self.plan('report', profile='conservative')
        candidates = [c for layer in plan['candidates'].values() for c in layer.values()]
        estimated = [c for c in candidates if c.get('error_estimated_from_rows')]
        self.assertEqual(len(estimated), rejected)
        for candidate in estimated:
            self.assertEqual(candidate['error_estimated_from_rows'], SCREEN_ROWS)
            self.assertGreater(candidate['weight_rel_l2'], plan['layer_gate'])


class ScreeningTests(unittest.TestCase):
    def outcomes(self, energy, errors, gate, runs):
        exact = math.sqrt(float(errors.sum() / energy.sum()))
        return exact, [screen_candidate(energy, lambda rows: errors[rows], gate, seed) for seed in range(runs)]

    def test_candidate_within_the_gate_is_never_rejected(self):
        generator = torch.Generator().manual_seed(5)
        energy = torch.rand(4096, generator=generator, dtype=torch.float64) + .01
        concentrated = torch.full((4096,), 1e-6, dtype=torch.float64)
        concentrated[17] = 1.
        for weights in (energy, concentrated):
            for share in (1., .5, .05, .001):
                # All of the error sits in a fraction of the rows, the hardest case for sampling.
                errors = weights * (torch.rand(4096, generator=generator) < share)
                if not float(errors.sum()):
                    continue
                errors = errors * (.0999 ** 2 * float(weights.sum()) / float(errors.sum()))
                exact, results = self.outcomes(weights, errors, .1, 150)
                self.assertLessEqual(exact, .1)
                self.assertTrue(all(result is None for result in results))

    def test_clear_misses_are_rejected_with_a_close_estimate(self):
        generator = torch.Generator().manual_seed(6)
        energy = torch.rand(4096, generator=generator, dtype=torch.float64) + .01
        errors = energy * (.15 ** 2) * (.8 + .4 * torch.rand(4096, generator=generator, dtype=torch.float64))
        exact, results = self.outcomes(energy, errors, .1, 50)
        self.assertTrue(all(result is not None for result in results))
        for result in results:
            self.assertAlmostEqual(result.relative_l2, exact, delta=.003)

    def test_undecidable_layers_fall_back_to_full_evaluation(self):
        fail = unittest.mock.Mock(side_effect=AssertionError('must not encode'))
        for energy in (torch.ones(4 * SCREEN_ROWS - 1), torch.zeros(4096), torch.full((4096,), math.nan),
                       torch.full((4096,), math.inf)):
            self.assertIsNone(screen_candidate(energy.double(), fail, .1, 0))
        self.assertIsNone(screen_candidate(torch.ones(4096).double(), fail, 0., 0))

    def test_sample_is_reproducible(self):
        energy = torch.arange(1, 4097, dtype=torch.float64)
        seen = []
        for _ in range(2):
            screen_candidate(energy, lambda rows: seen.append(rows) or energy[rows], .1, 3)
        self.assertTrue(torch.equal(torch.cat(seen[:2]), torch.cat(seen[2:])))


if __name__ == '__main__':
    unittest.main()
