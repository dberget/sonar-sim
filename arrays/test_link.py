import unittest
from dataclasses import replace

import numpy as np
import torch

from aperture import geometry
from lake3d import F
from link import Array, Budget, absorption, legacy_snr


class LinkTests(unittest.TestCase):
    def test_spherical_loss(self):
        a = Budget("A")
        self.assertAlmostEqual(
            a.loss_db(40) - a.loss_db(20), 40 * np.log10(2) + 0.04 * absorption(F, 15)
        )
        self.assertAlmostEqual(legacy_snr(40), -3.5193746, places=5)
        self.assertGreater(absorption(F, 5), absorption(F, 15))

    def test_gains(self):
        for design in "AB":
            b = Budget(design)
            self.assertAlmostEqual(
                replace(b, watts=40).snr(40) - b.snr(40), 10 * np.log10(2)
            )
            self.assertAlmostEqual(replace(b, watts=b.required(40, 12)).gain(40), 12)
            self.assertAlmostEqual(b.response_db(40, F), 0)
            self.assertLess(b.response_db(40, F + 60000), -6)
            self.assertGreater(b.noise()[1], max(b.ambient, b.noise()[0]))

    def test_reference_plane(self):
        for name, s in [("A", 1), ("B", 2)]:
            z = torch.tensor(geometry(12, 160))
            b = Budget(name)
            hw = Array(b, z, s, 555, [40], 1, 150000)
            v = torch.zeros((1, 1))
            w = hw.filter_points(torch.ones(1, 1, 12, 2), v, 2, F)
            self.assertAlmostEqual(
                float(20 * torch.log10(w[0, 0, 0, 0] / np.sqrt(s))),
                b.gain(40),
                places=4,
            )
            x = torch.zeros((1, 1, s * 12, 2))
            x[0, 0, 0, 0] = 1
            out = hw.channels(x, 2)
            self.assertEqual(float(out[:, :, 2:].norm()), 0)
            self.assertGreater(float(out[:, :, 1].norm()), 0)
