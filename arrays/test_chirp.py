import unittest

import numpy as np
import torch

from chirp import PULSE, compression, dictionary, features, lfm_gate, receive, solve
from lake3d import TILT, C, F, layouts


class ChirpTests(unittest.TestCase):
    def test_window_sum(self):
        delay = torch.linspace(-0.0011, 0.0011, 801, dtype=torch.float64)
        for width in (60000, 150000):
            windows = torch.stack([lfm_gate(delay, width, 5, j) for j in range(5)])
            ref = torch.polar(
                torch.ones_like(delay), -2 * torch.pi * F * delay
            ) * compression(delay, width, PULSE)
            torch.testing.assert_close(
                torch.view_as_complex(windows.mean(0)), ref, atol=1e-11, rtol=1e-11
            )

    def test_sampled_chirp(self):
        # Direct integration of delayed waveform against the local oscillator.
        t = ((np.arange(100000) + 0.5) / 100000 - 0.5) * PULSE
        delay = 17e-6

        def wave(x):
            return np.exp(2j * np.pi * (F * x + 0.5 * 150000 / PULSE * x * x)) * (
                abs(x) < PULSE / 2
            )

        ref = (wave(t - delay) * wave(t).conj()).reshape(5, -1).mean(1)
        actual = torch.stack(
            [
                lfm_gate(torch.tensor(delay, dtype=torch.float64), 150000, 5, j)
                for j in range(5)
            ]
        )
        np.testing.assert_allclose(
            torch.view_as_complex(actual).numpy(), ref, atol=1e-7
        )

    def test_noise_independent_of_segmentation(self):
        n = 2048
        r = torch.tensor([20.0])
        gen = torch.Generator().manual_seed(29)
        noise = torch.randn(1, n, 12, 2, generator=gen) * 10 ** (-25 / 20) / np.sqrt(2)
        data = (
            torch.tensor([[[0.0, 16.0, 12.0]]]).expand(n, 1, 3),
            torch.zeros(n, 1, 2),
            torch.zeros(1, n),
            noise,
            torch.ones_like(noise),
            1.5,
        )
        for s in (1, 2, 3):
            iq = receive(
                data, r, torch.linspace(-0.01, 0.01, 4), s, 0.24, 150000, 5, 77
            )
            power = iq.square().sum(-1).mean().item()
            self.assertAlmostEqual(power / (5 * 10 ** (-25 / 10)), 1.0, delta=0.04)

    def test_projector(self):
        z = next(z for name, s, z in layouts() if name == "A1x6_6-0.4")
        mat, angles, i, j = dictionary(20, z, 150000, 5, step=1)
        freq = F + np.arange(-2, 3) * 30000

        def steering(deg):
            v = np.sin(np.deg2rad(deg) - TILT)
            path = np.sqrt(400 + z * z - 40 * z * v) - 20
            return np.exp(-2j * np.pi * freq[:, None] * path / C)

        a, b = steering(19), steering(24)
        samples = np.stack([a, a + (0.5 + 0.4j) * b])
        iq = torch.view_as_real(torch.tensor(samples, dtype=torch.complex64))
        table = (
            torch.tensor(mat),
            torch.tensor(np.deg2rad(angles)),
            torch.tensor(i),
            torch.tensor(j),
        )
        fit = solve(iq, table, 5)
        self.assertEqual(float(fit[0, 4]), 0.0)
        np.testing.assert_allclose(np.rad2deg(fit[:, 2].numpy()), [19, 24], atol=0.001)
        self.assertAlmostEqual(float(fit[1, 4].rad2deg()), 19)
        # Verify an arbitrary pair projected onto the data via complex least squares.
        score = features(iq) @ table[0]
        idx = 301
        X = np.stack([steering(angles[i[idx]]), steering(angles[j[idx]])], -1)
        projected = X @ np.linalg.pinv(X) @ samples[1, ..., None]
        self.assertAlmostEqual(
            float(score[1, len(angles) + idx]),
            float(np.linalg.norm(projected) ** 2),
            places=4,
        )
