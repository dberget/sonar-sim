"""One fixed phase fan from a separate transmit line. No per-look transmissions."""

import os

import numpy as np

from link import Budget, absorption

FORWARD = os.environ.get("SONAR_FORWARD") == "1"
SUFFIX = "_forward" if FORWARD else ""


ALTERNATE = os.environ.get("SONAR_VIEW", "A") == "B"
if ALTERNATE:
    SUFFIX += "_B980"
F = 980000.0 if ALTERNATE else 1040000.0
C = 1480.0
R = 30.48
WATTS = 300
PULSE = 0.0018
B = Budget("A", watts=WATTS, pulse=PULSE)
ALPHA = absorption(F, B.temp) / 1000
PITCH = 0.124 / 156
U = (np.arange(156) - 77.5) * PITCH
# Quadratic phase with a maximum direction cosine of 0.92.
phase = 2 * np.pi * F / C * 0.92 * U**2 / 0.124
if FORWARD:
    # Allocate 65% of the aperture to launching the forward fan.
    # Invert the desired angular power density to get a phase gradient.
    q_grid = np.linspace(-0.92, 0.92, 8193)
    start = -0.70 if ALTERNATE else -0.73
    cdf = 0.35 * (q_grid + 0.92) / 1.84 + 0.65 * np.clip((q_grid - start) / 0.22, 0, 1)
    grad = np.interp(np.arange(1, 156) / 156, cdf, q_grid)
    phase = -2 * np.pi * F / C * PITCH * np.r_[0, np.cumsum(grad)]
DRIVE = np.exp(2j * np.pi * np.round(phase * 32 / (2 * np.pi)) / 32)
# Interpolate complex pressure across the direction-cosine axis.
Q = np.linspace(-1, 1, 16385)
AF = np.exp(2j * np.pi * F / C * np.outer(Q, U)) @ DRIVE / np.sqrt(len(U))


# Fresnel path expansion with quadratic phase indexed by (1-q²)/range.
# Sampled at 1/160 inverse metres, sufficient down to 2 m.
FOCUS = np.exp(-1j * np.pi * F / C * np.outer(U**2, np.arange(81) / 160))
FIELD = (np.exp(2j * np.pi * F / C * np.outer(Q, U)) * DRIVE) @ FOCUS / np.sqrt(len(U))


def tx(q, x, r=None):
    if r is None:
        pressure = np.interp(q, Q, AF)
    else:
        a = np.clip((q + 1) * 8192, 0, 16383.999999)
        b = np.clip(160 * (1 - q * q) / r, 0, 79.999999)
        i, j = a.astype(int), b.astype(int)
        u, v = a - i, b - j
        pressure = (1 - u) * ((1 - v) * FIELD[i, j] + v * FIELD[i, j + 1]) + u * (
            (1 - v) * FIELD[i + 1, j] + v * FIELD[i + 1, j + 1]
        )
    return pressure * np.sinc(0.0007 * F / C * q) * np.sinc(0.0035 * F / C * x)


def directivity():
    # Baffled array. Equal-solid-angle integration over its front hemisphere.
    z = (np.arange(512) + 0.5) / 512
    phi = np.arange(1024) * 2 * np.pi / 1024
    t = np.sqrt(1 - z[:, None] ** 2)
    return 2 / np.mean(abs(tx(t * np.sin(phi), t * np.cos(phi))) ** 2)


DI = 10 * np.log10(directivity())
SL = 170.8 + 10 * np.log10(B.efficiency * WATTS) + DI


# Reference 0.025 scatterer is assigned -35 dB TS. Set noise in solver units.
def weight(ts):
    return 0.025 * 10 ** ((ts + 35) / 20)


def noise():
    snr = SL - B.loss_db(R, F) - 35 - B.noise()[1] + 10 * np.log10(PULSE)
    return (
        weight(-35)
        * (10 / R) ** 2
        * 10 ** (-2 * R * ALPHA / 20)
        / np.sqrt(2 * 10 ** (snr / 10))
    )


SIGMA = noise()
if __name__ == "__main__":
    print("DI scale", DI, "SL scale", SL, "noise", SIGMA, "absorption", ALPHA)
    q = np.sin(np.deg2rad(np.arange(0, 113) - 45))
    print("source at 6 deg", SL + 20 * np.log10(abs(tx(q[6], 0))))
