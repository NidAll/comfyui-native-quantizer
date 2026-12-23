"""Boundary-based W4A8 code assignment equals the FP32 distance comparison it replaced."""
import unittest

import torch

from tests.support import isolated_module as setUpModule
from native_quantizer.codecs.w4a8 import _fixed_w4a8_codebook, _nearest_boundaries, assign_codes
from native_quantizer.errors import PolicyError


def by_distance(values, codebook):
    """The former implementation: compare FP32 distances to both neighbors, ties low."""
    last = codebook.numel() - 1
    position = torch.searchsorted(codebook, values.contiguous(), out_int32=True)
    high = position.clamp(max=last)
    low = position.sub(1).clamp(min=0)
    return torch.where((values - codebook[high]).abs() < (values - codebook[low]).abs(), high, low)


def neighbors(values, steps=3):
    """Every value with the FP32 numbers right below and above it."""
    result = [values]
    for direction in (-torch.inf, torch.inf):
        moved = values
        for _ in range(steps):
            moved = torch.nextafter(moved, torch.tensor(direction))
            result.append(moved)
    return torch.cat(result)


class AssignmentTests(unittest.TestCase):
    def codebooks(self):
        generator = torch.Generator().manual_seed(11)
        yield 'fixed', _fixed_w4a8_codebook()
        yield 'symmetric', torch.linspace(-1, 1, 16)
        yield 'integers', torch.arange(-8, 8, dtype=torch.float32)
        yield 'duplicates', torch.tensor([-1, -1, -.5, -.5, -.5, -.1, 0, 0, 0, .1, .1, .4, .4, .9, 1, 1])
        yield 'all equal', torch.full((16,), .25)
        yield 'signed zeros', torch.tensor([-1, -.5, -0., 0., .5, 1])
        yield 'wide range', torch.tensor([-1e30, -1e-30, -1e-38, 0, 1e-38, 1e-30, 1, 1e30])
        for index in range(60):
            scale = 10. ** float(torch.randint(-6, 3, (1,), generator=generator))
            yield f'random {index}', torch.sort(torch.randn(16, generator=generator) * scale)[0]

    def test_codes_match_the_distance_rule_everywhere(self):
        generator = torch.Generator().manual_seed(12)
        for name, codebook in self.codebooks():
            with self.subTest(codebook=name):
                spread = float(codebook.abs().max()) + 1e-6
                midpoints = codebook[:-1] / 2 + codebook[1:] / 2
                boundaries = torch.tensor(_nearest_boundaries(tuple(codebook.tolist())))
                tiny = torch.randn(4000, generator=generator) * 10. ** torch.randint(
                    -44, 1, (4000,), generator=generator).float()
                values = torch.cat([
                    torch.randn(20000, generator=generator) * spread, tiny, midpoints + tiny[:15 * 200].reshape(200, 15)[
                        :, :midpoints.numel()].reshape(-1, midpoints.numel()).mean(0),
                    neighbors(codebook), neighbors(midpoints), neighbors(boundaries),
                    torch.tensor([0., -0., torch.nan])])
                self.assertTrue(torch.equal(assign_codes(values, codebook), by_distance(values, codebook)))

    def test_boundary_is_the_last_value_that_rounds_down(self):
        for name, codebook in self.codebooks():
            distinct = codebook[:-1] < codebook[1:]
            boundary = torch.tensor(_nearest_boundaries(tuple(codebook.tolist())))
            after = torch.nextafter(boundary, torch.tensor(torch.inf))
            for value, wins in ((boundary, False), (after, True)):
                upper_wins = (value - codebook[1:]).abs() < (value - codebook[:-1]).abs()
                self.assertTrue(bool((upper_wins[distinct] == wins).all()), name)

    def test_rounded_ties_far_from_the_midpoint_choose_the_lower_code(self):
        # 0.5 - 1e-9 and 1e-9 + 0.5 both round to 0.5, so 1e-9 ties although it is above 0.
        self.assertEqual(assign_codes(torch.tensor([1e-9, 1e-3]), torch.tensor([-.5, .5])).tolist(), [0, 1])

    def test_shape_dtype_and_order_checks(self):
        values = torch.randn(3, 4, 16)
        codes = assign_codes(values.transpose(0, 1), _fixed_w4a8_codebook())
        self.assertEqual((codes.dtype, codes.shape), (torch.int32, (4, 3, 16)))
        for codebook in (torch.tensor([1., 0.]), torch.tensor([1.]), torch.tensor([0., torch.nan])):
            with self.assertRaises(PolicyError):
                assign_codes(values, codebook)


if __name__ == '__main__':
    unittest.main()
