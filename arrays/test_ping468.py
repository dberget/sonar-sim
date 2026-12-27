import tempfile
import unittest

import numpy as np

import ping468 as p
from blind468 import echo
from live468 import peaks, spectrum
from spin468 import DT
from test_elements468 import target
from transmit468 import PULSE


class SinglePing(unittest.TestCase):
    def test_timing(self):
        self.assertLess(2 * p.RANGES[-1] / p.C + PULSE, DT)
        self.assertLess(2 * p.RANGES[-1] / p.C * p.FS, p.N)

    def test_adc(self):
        x = np.zeros((468, p.N), dtype="F")
        x[0, 1] = 10 + 10j
        y, n = p.digitize(x, 123, np.float64(0))
        self.assertEqual(n, 2)
        self.assertTrue(np.isfinite(y).all())

    def test_fast_replay(self):
        with tempfile.TemporaryDirectory() as td:
            lib = p.m.build(td, "ping468.cpp")
            t = round(2 * p.R * p.FS / p.C)
            ref = p.record(lib, target(p.R, 6, 2))[p.MIDDLE, t]
            approx = echo(p.R, 6, 2, 0, np.array([t / p.FS]))[:, 0]
            self.assertLess(np.linalg.norm(approx - ref) / np.linalg.norm(ref), 0.01)

    def test_pair_and_control(self):
        t = np.array([round(2 * p.R * p.FS / p.C) / p.FS])

        def pt(el, phase):
            return echo(p.R, el, 0, phase, t)[:, 0]

        self.assertEqual(peaks(spectrum(pt(6, 0), p.R))[1], 0)
        offset = np.rad2deg(0.5 * p.D / p.R)
        a, dip = peaks(spectrum(pt(6 - offset, 0) + pt(6 + offset, 1.3), p.R))
        self.assertGreater(dip, 3)
        self.assertAlmostEqual(np.deg2rad(a[1] - a[0]) * p.R, p.D, delta=0.07)

    def test_fresnel_against_exact(self):
        import transmit468 as tx

        for r in [4.1, 30.48]:
            q = np.sin(np.deg2rad(np.array([-43.0, -39.0, 0.0, 45.0])))
            d = np.sqrt(r * r + tx.U**2 - 2 * r * q[:, None] * tx.U)
            pressure = (
                np.exp(-2j * np.pi * tx.F / tx.C * (d - r)) @ tx.DRIVE
            ) / np.sqrt(len(tx.U))
            np.testing.assert_allclose(
                tx.tx(q, 0, r), pressure * np.sinc(0.0007 * tx.F / tx.C * q), atol=0.025
            )
