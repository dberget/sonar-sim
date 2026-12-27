import unittest

import numpy as np
import torch

from aperture import (
    BANDS,
    BW,
    TILT,
    C,
    F,
    coherent_predict,
    coherent_table,
    geometry,
    predict,
    table,
)
from chirp import solve


class ArraySweep(unittest.TestCase):
    def test_baseline(self):
        z = geometry(6, 40.5)
        np.testing.assert_allclose((z - z[0]) * 1000, [0, 6.75, 13, 21.5, 31, 40.5])
        np.testing.assert_allclose(np.diff(geometry(10, 0)), C / (2 * F))
        for rows in (6, 8, 10, 12):
            self.assertAlmostEqual(np.ptp(geometry(rows, 120)), 0.12)

    def test_same_decisions_as_chirp(self):
        lookup = table(25, geometry(6, 40.5), "cpu")
        iq = torch.randn(16, 5, 6, 2, generator=torch.Generator().manual_seed(33))
        one, deep, other, valid = predict(iq, lookup, 1).T
        old = solve(iq, lookup, BANDS)
        torch.testing.assert_close(one, old[:, 0])
        torch.testing.assert_close(torch.where(valid.bool(), deep, one), old[:, 2])
        torch.testing.assert_close(valid * other, old[:, 4])

    def test_two_unknown_angles(self):
        z = geometry(10, 120)
        lookup = coherent_table(25, z, "cpu")
        f = F + np.arange(-2, 3) * BW / BANDS

        def ray(deg):
            v = np.sin(np.deg2rad(deg) - TILT)
            path = np.sqrt(25**2 + z * z - 50 * z * v) - 25
            return np.exp(-2j * np.pi * f[:, None] * path / C)

        bed = ray(27) * np.exp(1j * np.arange(5)[:, None])
        target = ray(22) * (0.4 + 0.2j)
        iq = torch.view_as_real(
            torch.tensor(np.stack([bed, bed + target]), dtype=torch.complex64)
        )
        pred = coherent_predict(iq, lookup, 1)
        self.assertEqual(pred[0, -1], 0)
        self.assertEqual(pred[1, -1], 1)
        np.testing.assert_allclose(pred[1, 1:3].rad2deg(), [27, 22], atol=0.001)
