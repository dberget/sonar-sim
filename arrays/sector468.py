"""Ideal simultaneous, separable sector transmissions with a soft overlap."""

import tempfile

import numpy as np

import elements468 as m
from spin468 import CACHE, RPM, STEPS, scene


def pattern(theta):
    # Smooth constant total power crossfade over 30 degrees, 40 dB isolation.
    t = np.clip((np.rad2deg(theta) - 30) / 30, 0, 1)
    a = 0.01 + (np.pi / 2 - 0.02) * t * t * (3 - 2 * t)
    return np.stack((np.cos(a), np.sin(a)))


def split(lib, chunks, n, arr, angles=m.ANGLE, ranges=m.RANGE):
    xyz = np.concatenate([p for p, w, k in chunks])
    illumination = pattern(np.arctan2(xyz[:, 2], xyz[:, 1]))
    weights = pattern(angles)
    pts = m.points(chunks, RPM)
    out = np.zeros((len(angles), len(ranges), 5))
    for i in range(2):
        src = pts.copy()
        src[:, 4:] *= illumination[i, :, None]
        raw = m.record(lib, arr, src, RPM, noise_seed=560 + n + 100 * i)
        mask = weights[i] > 0.011
        out[mask] += weights[i, mask, None, None] ** 2 * m.focus(
            lib, arr, raw, RPM, angles[mask], ranges, bands=True
        )
        del raw
    return out / (weights**4).sum(0)[:, None, None]


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        lib = m.build(td)
        chunks = m.s.lake()
        for n in sorted(STEPS, key=abs):
            b = split(lib, scene(chunks, n), n, m.layout())
            np.save(CACHE / f"sector{n}.npy", b.mean(2).astype("f"))
            print(n, flush=True)
