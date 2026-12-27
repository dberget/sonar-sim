import tempfile
import unittest

import numpy as np

from original_lakes import arr, gain, m, p, point, target


class OriginalReplay(unittest.TestCase):
    def test_local_pulse(self):
        with tempfile.TemporaryDirectory() as td:
            lib = m.build(td)
            r = 29.15
            mid = round(2 * r * m.FS / m.C)
            sl = slice(mid - 64, mid + 64)
            full = m.record(
                lib, arr, m.points(target(r, 6.0, 3.0), p.RPM), p.RPM, errors=False
            )
            ref = full[:, sl] * gain
            local = point(lib, np.zeros_like(full), sl, r, 6.0, 3.0, 0.0)
            np.testing.assert_allclose(local, ref, atol=2e-7, rtol=1e-5)
