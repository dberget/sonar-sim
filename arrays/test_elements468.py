"""Geometry, time of flight and calibration checks for the element simulator."""

import tempfile
import unittest

import numpy as np

import elements468 as m


def target(r, angle, az=0):
    t, p = np.deg2rad([angle, az])
    return [
        (
            r * np.array([[np.cos(t) * np.sin(p), np.cos(t) * np.cos(p), np.sin(t)]]),
            np.array([1.0]),
            "point",
        )
    ]


class TestEcho(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lib = m.build(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_dimensions(self):
        for angle in [0, 8, 16]:
            xyz = m.layout(angle).reshape(3, 156, 3)
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(xyz, axis=1), axis=-1), 0.146 / 156
            )
            self.assertEqual(len(np.unique(xyz.reshape(-1, 3), axis=0)), 468)
            self.assertLess(np.ptp(xyz[:, :, 0]), 0.0478)

    def test_path(self):
        # Compare each C++ channel phase against a direct fixed-point travel-time solution.
        arr = m.layout()
        pt = target(40, 6, 4)
        for rpm in [0, 20]:
            raw = m.record(self.lib, arr, m.points(pt, rpm), rpm, errors=False)
            x, y, z = pt[0][0][0]
            tau = 80 / m.C
            for _ in range(5):
                t = tau * rpm * np.pi / 30
                p = np.stack(
                    np.broadcast_arrays(
                        x * np.cos(t) - y * np.sin(t), y * np.cos(t) + x * np.sin(t), z
                    ),
                    axis=-1,
                )
                tau = (40 + np.linalg.norm(p - arr, axis=1)) / m.C
            v = raw[np.arange(468), np.rint(tau * m.FS).astype(int)]
            np.testing.assert_allclose(
                v / abs(v), np.exp(-2j * np.pi * tau[:, None] * m.FREQ), atol=0.00015
            )

    def test_focus(self):
        arr = m.layout()
        sig = m.record(self.lib, arr, m.points(target(40, 6), 0), 0, False)
        angles = np.deg2rad(np.arange(4, 8.01, 0.05))
        ranges = np.arange(39.95, 40.051, 0.0025)
        power = m.focus(self.lib, arr, sig, 0, angles, ranges)
        i, j = np.unravel_index(power.argmax(), power.shape)
        self.assertAlmostEqual(np.rad2deg(angles[i]), 6, places=4)
        self.assertAlmostEqual(ranges[j], 40, places=4)


if __name__ == "__main__":
    unittest.main()
