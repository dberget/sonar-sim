"""Local peak visibility in the current overview before scan conversion."""

import csv
import tempfile

import numpy as np

from coherent468 import EL
from lake_sweep import (
    ALTERNATE,
    FORWARD,
    KINDS,
    arr,
    bottom,
    captures,
    fit,
    idx,
    p,
    rs,
    surface,
)
from sun_bench import A, overview_bank


def dip(power, angles, el, r):
    # Score the best two local peaks within 10 cm of the expected positions.
    peaks = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    y = np.deg2rad(angles[peaks] - el) * r
    best = 0.0
    for left in peaks[abs(y + p.D / 2) < 0.1]:
        for right in peaks[abs(y - p.D / 2) < 0.1]:
            if abs(np.deg2rad(angles[right] - angles[left]) * r - p.D) > 0.07:
                continue
            floor = max(1e-30, power[left : right + 1].min())
            best = max(best, 10 * np.log10(min(power[left], power[right]) / floor))
    return best


def run():
    assert FORWARD and not ALTERNATE
    blocks = overview_bank(arr)
    beams = [next(b for i, j, b in blocks if i <= k < j) for k in idx]
    with (
        tempfile.TemporaryDirectory() as td,
        (p.m.OUT / "lake_picture.csv").open("w") as file,
    ):
        lib = p.m.build(td, "ping468.cpp")
        w = csv.writer(file)
        w.writerow(
            [
                "kind",
                "seed",
                "draw",
                "count",
                "ts",
                "range",
                "el",
                "dip_db",
                "adaptive_dip_db",
            ]
        )
        for i, kind in enumerate(KINDS):
            for seed in range(70000 + i * 100, 70008 + i * 100):
                for j, count, ts, r, az, el, x, depth in captures(lib, kind, seed, 15):
                    k = abs(rs - r).argmin()
                    power = abs(beams[k] @ x[:, k]) ** 2
                    power *= np.minimum(
                        500 * power / max(1e-20, (abs(x[:, k]) ** 2).mean()), 1
                    )
                    center, broad = bottom(x)
                    f = fit(center, surface(x, center), broad)
                    y = f.w @ (f.phase[:, k] * x[:, k])
                    adaptive = (abs(f.d @ y) ** 2).reshape(-1, len(EL)).max(0)
                    w.writerow(
                        [
                            kind,
                            seed,
                            j,
                            count,
                            ts,
                            r,
                            el,
                            dip(power, A, el, r),
                            dip(adaptive, EL, el, r),
                        ]
                    )
            file.flush()
            print(kind, flush=True)


if __name__ == "__main__":
    run()
