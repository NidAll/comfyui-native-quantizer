"""Row screening on CUDA: only layers encoded in chunks, and never a different plan."""
import unittest
from unittest.mock import patch

from tests.support import isolated_module as setUpModule
from native_quantizer.planning import mixed
from tests.cpu.test_mixed_screening import PlanCase


class MixedScreeningCudaTests(PlanCase):
    def test_chunked_layers_are_screened_and_plans_match_full_evaluation(self):
        with patch.object(mixed, '_quant_work_bytes', return_value=1 << 40):
            for profile in ('balanced', 'conservative'):
                with self.subTest(profile=profile):
                    self.assert_same_plan(profile, device='cuda', profile=profile, enable_w6a8=True, max_memory='32M')

    def test_layers_that_fit_the_budget_are_measured_in_full(self):
        _, rejected, plan = self.plan('whole', device='cuda', profile='conservative')
        self.assertEqual(rejected, 0)
        self.assertFalse(any(candidate.get('error_estimated_from_rows')
                             for layer in plan['candidates'].values() for candidate in layer.values()))


if __name__ == '__main__':
    unittest.main()
