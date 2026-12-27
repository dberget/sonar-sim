"""One ping with continuous receive refocus and complementary spatial tapers."""

import numpy as np

import ping468 as p
from coherent468 import AZ, EL
from live468 import K
from sunfit468 import SunFit


def phases(rs, arr):
    # Differential path vs block center at the center of the detail sector.
    yaw = 2 * rs / p.C * p.RPM * np.pi / 30
    el = np.deg2rad(6)
    unit = np.column_stack(
        (
            -np.sin(yaw) * np.cos(el),
            np.cos(yaw) * np.cos(el),
            np.full(len(rs), np.sin(el)),
        )
    )
    path = np.sqrt(rs**2 + (arr**2).sum(1)[:, None] - 2 * rs * (arr @ unit.T)) - rs
    return np.exp(1j * K * (path - path.mean(1, keepdims=True))).astype("F")


class MultiFocus(SunFit):
    def __init__(self, rs, arr, dual=True, band=None):
        super().__init__(rs, arr, band)
        self.phase = phases(rs, arr)
        if dual:
            # Independently steer a softer inner aperture and a rim-emphasized
            # aperture in acquisition. Retain the full aperture for the fit.
            u = (arr[:, 2] - arr[:, 1]) / np.sqrt(2)
            u /= abs(u).max()
            tap = np.cos(np.pi * u)

            def view(w):
                # Apply taper in the clutter-suppressed receiver domain.
                return (
                    self.d.reshape(len(AZ), len(EL), -1)[::2, ::7].reshape(-1, len(arr))
                    * w.astype("f")
                ) @ self.w

            self.mat = np.vstack(
                [view(1 + 0.72 * tap), view(1 - 0.72 * tap)]
            ) / np.sqrt(2.0)
            self.mat = self.mat.astype("F")

    def focus(self, x):
        return self.phase * x


def make_fit(rs, arr, strategy):
    if strategy == "standard":
        return SunFit(rs, arr)
    if strategy in ("phase", "dual"):
        return MultiFocus(rs, arr, strategy == "dual")
    raise ValueError(strategy)
