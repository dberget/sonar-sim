import unittest

import numpy as np

from sonar_gain import GAINS, sweep
from sonar_images import EL, align, fusion, rs, score


class ImageTests(unittest.TestCase):
    def test_image_peaks(self):
        image = np.zeros((len(EL), len(rs)))
        image[73, 50] = 0.004
        self.assertEqual(score(image, rs[50], EL[80]), (0, 0))
        image[87, 50] = 0.004
        self.assertEqual(score(image, rs[50], EL[80]), (1, 1))
        self.assertEqual(score(image, rs[90], EL[80]), (0, 1))
        image[74:87, 50] = 0.001
        hit, _ = sweep(image, "adaptive", rs[50], EL[80])
        self.assertTrue(hit[GAINS == 0].item())
        self.assertFalse(hit[GAINS == 10].item())

    def test_alignment(self):
        shift = align(np.array([[40, 6, 2]]), np.array([[42, 5.95, 6]]))
        self.assertEqual(shift, (1, -2))
        a = np.zeros((10, 10))
        a[4, 4] = 1
        b = np.zeros_like(a)
        b[3, 6] = 1
        np.testing.assert_array_equal(fusion(a, b, shift), a)
