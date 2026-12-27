"""Generate matched spinning receiver measurements and image products."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from coherent468 import AZ, EL
from lake_sweep import (
    ALTERNATE,
    FORWARD,
    KINDS,
    ORIGINAL,
    arr,
    bottom,
    captures,
    fit,
    idx,
    p,
    pulse_ok,
    rs,
    surface,
)
from sun_bench import A, overview_bank

CACHE = Path(tempfile.gettempdir()) / (
    "original468_v1" if ORIGINAL else "sun_images_256_v1"
)
SEEDS = 5
DRAWS = 6


def path(kind, seed, mode):
    return CACHE / f"{kind}_{seed}_{mode}.npz"


def products(x):
    center, broad = bottom(x)
    f = fit(center, surface(x, center), broad)
    y = f.w @ f.focus(x)
    d = f.d.reshape(len(AZ), len(EL), -1)
    b = d[::3].reshape(-1, len(arr)) @ y
    im = (abs(b) ** 2).reshape(-1, len(EL), len(rs)).max(0)
    candidates = np.full((3, 9), np.nan)
    for n, (i, a, score) in enumerate(f.run(x)):
        ia, ie = f.primary
        candidates[n, :3] = i, EL[ie], AZ[ia]
        if score < 3 or not np.all(np.isfinite(a)):
            continue
        # Solve for complex source amplitudes in the whitened measurement.
        ia = np.argmin(abs(AZ - f.pair_az))
        ie = np.clip(np.rint((a - EL[0]) / 0.05).astype(int), 0, len(EL) - 1)
        design = d[ia, ie].conj().T
        coef = np.linalg.lstsq(design, y[:, i], rcond=None)[0]
        confidence = pulse_ok(f, x, i, a) and a.min() > 2.6 and a.max() < 8.9
        candidates[n] = [
            i,
            a.mean(),
            f.pair_az,
            *a,
            *abs(coef) ** 2,
            score,
            float(confidence),
        ]
    return im, candidates


def main(mode):
    assert FORWARD and ALTERNATE == (mode == "B")
    CACHE.mkdir(exist_ok=True)
    blocks = overview_bank(arr)
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        for k, kind in enumerate(KINDS):
            for seed in range(96000 + k * 100, 96000 + k * 100 + SEEDS):
                file = path(kind, seed, mode)
                if file.exists():
                    continue
                images = []
                params = []
                cases = []
                before = []
                for j, count, ts, r, az, el, x, _ in captures(
                    lib, kind, seed, DRAWS, mode != "now"
                ):
                    cases.append([j, count, ts, r, az, el])
                    if mode == "now":
                        overview = np.zeros((len(EL), len(rs)), np.float32)
                        for lo, hi, bank in blocks:
                            ids = np.flatnonzero((idx >= lo) & (idx < hi))
                            if not len(ids):
                                continue
                            v = x[:, ids]
                            power = abs(bank @ v) ** 2
                            power *= np.minimum(
                                500 * power / np.maximum(1e-20, (abs(v) ** 2).mean(0)),
                                1,
                            )
                            for m, i in enumerate(ids):
                                overview[:, i] = np.interp(
                                    EL, A[: len(bank)], power[:, m]
                                )
                        before.append(overview)
                    im, c = products(x)
                    images.append(im)
                    params.append(c)
                np.savez(file, images=images, params=params, cases=cases, before=before)
            print(mode, kind, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
