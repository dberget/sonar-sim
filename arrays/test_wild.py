import unittest

import numpy as np
import torch

from bottom import bed
from lake3d import F
from roam import Head, spectrum
from wave_trials import windows
from waves import L, N, emit, model, patterns, profile
from wild import spectra


class Exploration(unittest.TestCase):
    def test_anchor(self):
        for name in "AB":
            _, curve, power = spectrum(name, Head())
            np.testing.assert_allclose(curve, spectra(name)["PP"][1])
            self.assertAlmostEqual(power, 8)

    def test_off_axis(self):
        xyz, *_ = bed(torch.tensor([40.0]), 101, 0.15, height=0.6, lateral=0.18)
        np.testing.assert_allclose(xyz[:, -1].norm(dim=-1), 40, atol=1e-5)
        np.testing.assert_allclose(xyz[:, -1, 0], 0.18)

    def test_matched(self):
        channel = model("B")
        for label, f, taper in patterns(channel):
            if label not in ("linear", "sine3", "dwell_0.5_1_1"):
                continue
            ref, w = emit(f, taper, *channel)
            self.assertAlmostEqual(w, 8)
            curve, gate = windows(ref, "cpu")
            self.assertAlmostEqual(
                np.mean(10 ** (curve / 10)), (abs(ref) ** 2).sum() / (N * L)
            )
            self.assertEqual(profile(ref, 0).argmax(), N // 2)
            for j in range(5):
                np.testing.assert_allclose(
                    gate(torch.tensor([0.0]), 150000, 5, j, F), [[1, 0]], atol=1e-6
                )
