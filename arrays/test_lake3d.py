import math
import unittest

import torch

from lake3d import C, F, bar, echoes, estimate, layouts, profile, widths


class Physics(unittest.TestCase):
    def test_aperture_quadrature(self):
        r = torch.tensor([5.0, 20.0, 40.0])
        x = r * 0.018
        for s in [1, 2, 3]:
            torch.testing.assert_close(
                bar(r, x, 0.48, s), bar(r, x, 0.48, s, 1536), atol=0.001, rtol=0.001
            )

    def test_far_field_first_null(self):
        r = torch.tensor([10000.0])
        self.assertLess(bar(r, r * C / F / 0.24, 0.24, 1).norm(), 0.001)

    def test_opposite_phase_cancels(self):
        xyz = torch.tensor([[[0.0, 16.0, 12.0], [0.0, 16.0, 12.0]]])
        amp = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
        iq = echoes(
            xyz, amp, torch.tensor([[20.0]]), torch.tensor([-0.01, 0.01]), 2, 1.5
        )
        self.assertEqual(float(iq.norm()), 0.0)

    def test_known_depression(self):
        r = torch.tensor([20.0])
        a = math.radians(34)
        xyz = torch.tensor([[[0.0, 20 * math.cos(a), 20 * math.sin(a)]]])
        for name, segments, positions in layouts():
            if not name.endswith("-0.4"):
                continue
            z = r.new_tensor(positions)
            iq = echoes(
                xyz, torch.tensor([[[1.0, 0.0]]]), r[:, None], z, segments, 3.576
            )
            angle, q = estimate(iq[:, None], r, z, segments, 3.576)
            self.assertAlmostEqual(float(angle.rad2deg()), 34, delta=0.021)
            self.assertAlmostEqual(float(q), 1, places=4)

    def test_two_halves_equal_at_rest(self):
        r = torch.tensor([20.0])
        p1, p2 = [profile(r, s, 0)[0] for s in (1, 2)]
        self.assertEqual(widths(p1), widths(p2))
        self.assertAlmostEqual(widths(p1), 23, delta=1)
