"""Broad pulse, single-band spinning head. SI units except angles in degrees."""

import tempfile
from pathlib import Path

import numpy as np

import elements468 as m
from spin468 import RPM, STEPS, scene
from test_elements468 import target
from transmit468 import ALPHA, SIGMA, SUFFIX, F, tx

C = m.C
FS = 59200.0
N = 4096
SIG = 70e-6
CACHE = Path(tempfile.gettempdir()) / ("oneping468_fan3" + SUFFIX)
ARR = m.layout(2, 2, 124)
MIDDLE = slice(156, 312)
R = 30.48
D = 0.3556
RANGES = np.arange(0.25, 46.001, 0.025)
TIME = 2 * RANGES / C
CAL = np.random.default_rng(156)
GAIN = 10 ** (CAL.normal(0, 0.1, 468) / 20) * np.exp(
    1j * np.deg2rad(CAL.normal(0, 0.8, 468))
)


def sources(chunks, rpm):
    xyz = np.concatenate([p for p, w, k in chunks])
    v = np.concatenate([w for p, w, k in chunks])
    x, y, z = xyz.T
    r = np.linalg.norm(xyz, axis=1)
    yaw = 2 * r / C * rpm * np.pi / 30
    xx = x * np.cos(yaw) - y * np.sin(yaw)
    yy = x * np.sin(yaw) + y * np.cos(yaw)

    def patch(x, y):
        return np.sinc(0.00070 * F / C * (z - y) / np.sqrt(2) / r) * np.sinc(
            0.0035 * F / C * x / r
        )

    v = (
        v
        * tx((z - y) / np.sqrt(2) / r, x / r, r)
        * patch(xx, yy)
        * (10 / r) ** 2
        * 10 ** (-ALPHA * r / 10)
    )
    v[y + z < 0] = 0
    return np.column_stack((xx, yy, z, r, v.real, v.imag))


def record(lib, chunks, rpm=RPM, arr=ARR):
    q = sources(chunks, rpm)
    raw = np.zeros((len(arr), N), np.complex64)
    m.parallel(
        lib.ping,
        len(arr),
        len(q),
        N,
        FS,
        C,
        rpm * np.pi / 30,
        np.array([F]),
        arr,
        q,
        raw,
    )
    h = np.exp(-0.5 * (np.fft.fftfreq(N, 1 / FS) * 2 * np.pi * SIG) ** 2)
    h /= h.mean()
    return np.fft.ifft(np.fft.fft(raw) * h.astype("f")).astype("F")


def digitize(iq, seed, noise=SIGMA):
    # Fixed per-element calibration, range gain, 12-bit complex baseband.
    rng = np.random.default_rng(seed)
    gain = np.clip((np.arange(N) * C / (2 * FS) / 10) ** 2, 0.1, 25).astype("f")
    cal = GAIN
    if len(iq) != len(GAIN):
        c = np.random.default_rng(156)
        cal = 10 ** (c.normal(0, 0.1, len(iq)) / 20) * np.exp(
            1j * np.deg2rad(c.normal(0, 0.8, len(iq)))
        )
    x = iq * cal[:, None].astype("F") + np.float32(noise) * (
        rng.standard_normal(iq.shape, dtype="f")
        + 1j * rng.standard_normal(iq.shape, dtype="f")
    )
    x *= gain
    assert x.dtype == np.complex64
    out = x.view("f")
    clip = np.count_nonzero(abs(out) > 0.25)
    out[:] = np.rint(np.clip(out * 8192, -2048, 2047)) / 8192
    return x / gain, clip


def add_targets(lib, n, base, count=2):
    for i in range(count):
        a = 6 + np.rad2deg((i - 0.5) * D / R) if count == 2 else 6
        p, v, k = target(R, a, -4 * n)[0]
        base += record(lib, [(p, v * 0.025 * np.exp(1j * (1.3 * i + 0.5 * n * i)), k)])
    return base


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        lib = m.build(td, "ping468.cpp")
        chunks = m.s.lake()
        for n in sorted(STEPS, key=abs):
            raw = record(lib, scene(chunks, n))
            np.save(CACHE / f"lake{n}.npy", raw)
            print(n, abs(raw).max(), flush=True)
