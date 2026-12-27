import unittest

import numpy as np

import adaptive as a
import flash
from array_replay import capture, replay, weights


class TestArray(unittest.TestCase):
    def setUp(self):
        self.old = a.Z, a.RX, flash.Z, flash.RX

    def tearDown(self):
        a.Z, a.RX, flash.Z, flash.RX = self.old

    def test_pattern(self):
        for name, n in [("A", 2), ("B", 3)]:
            for i, dt in enumerate(a.TIME):
                tx, rx = flash.segment_patterns(name, dt)
                y = tx * (rx @ weights(name, i, 0)) * np.sqrt(2 / n)
                np.testing.assert_allclose(
                    y * np.exp(-1j * np.angle(y[512])),
                    flash.horizontal(name, dt)[1],
                    atol=1e-12,
                )

    def test_replay(self):
        for name, n in [("A", 2), ("B", 3)]:
            pkt, online = capture(name, 410001)
            self.assertEqual(pkt["channels"].shape, (3, len(a.freq), 12, n))
            self.assertNotIn("truth", pkt)
            np.testing.assert_allclose(online, replay(pkt))
            view = replay(pkt, 0.15)
            self.assertTrue(np.isfinite(view).all())
            self.assertFalse(np.allclose(view, online))
            with self.assertRaises(ValueError):
                replay(dict(pkt, rows_m=a.Z * 2))
