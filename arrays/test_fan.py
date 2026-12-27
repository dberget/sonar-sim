import unittest

import numpy as np

from fan import GAP, IDX, PHASE, acquire, candidates, lags, look, tracks
from fan_capture import TIME, TX, patterns
from fan_drive import drive
from flash import freq, segment_patterns


class FanTests(unittest.TestCase):
    def test_parallel(self):
        for name, n in [("A", 2), ("B", 3)]:
            for i, dt in enumerate(TIME):
                tx, rx = segment_patterns(name, dt)
                np.testing.assert_allclose(
                    patterns(name, i, 0), tx[:, None] * rx * np.sqrt(2 / n)
                )
            np.testing.assert_allclose(
                np.linalg.norm(look(name, 0.22), axis=-1), 1, atol=1e-6
            )
        self.assertTrue(np.all(np.diff(TX) != 0))

    def test_recording(self):
        raw = np.zeros((5, 2, len(freq), 12, 2), dtype="complex64")
        (x, c), (y, h) = acquire(raw, 777)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(c, h)

    def test_motion(self):
        field = np.zeros((len(GAP), 3, 5, len(lags)), dtype="complex64")
        field[7, 1, np.arange(5), IDX[2, :, 64]] = PHASE[3].conj()
        np.testing.assert_allclose(tracks(field)[7, 1, 2, :, 64], PHASE[3].conj())
        field += 0.001
        d = 12 - GAP
        peaks, features, beams = candidates(field, d)
        np.testing.assert_allclose(peaks[-1][1:], [40, d[7]])
        np.testing.assert_allclose(features[0][:2], [40, d[7]])
        self.assertEqual(len(beams[0]), 15)

    def test_voltage(self):
        self.assertTrue(np.all(drive() * np.sqrt(32) < [140, 0.85]))
