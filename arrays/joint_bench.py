"""Benchmark acquisition search, three-strip overview and 24 two-source fits."""

import csv
import tempfile
from time import perf_counter

import numpy as np

import ping468 as p
from coherent468 import Processor
from joint_holdout import HOLD
from runlive468 import levels
from test_elements468 import target
from transmit468 import weight


def benchmark():
    processor = Processor()
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        for n in sorted(p.STEPS, key=abs):
            lake = np.load(HOLD / f"lake{n}.npy")
            # One stationary pair swept over by the moving head.
            for i in [-1, 1]:
                pt, v, k = target(
                    p.R, 6 + i * np.rad2deg(p.D / (2 * p.R)), -4 * (n + 0.5)
                )[0]
                lake += p.record(
                    lib, [(pt, v * weight(-55) * np.exp(1j * i * 0.65), k)]
                )
            x, clip = p.digitize(lake, 156 + n)
            img, detail = processor.frame(x)
            peak = levels(img)[0]
            idx = min(detail, key=lambda i: abs(p.RANGES[i] - p.R))
            a, d = detail[idx]
            sep = np.deg2rad(a[1] - a[0]) * p.RANGES[idx]
            for j in range(6):
                t = perf_counter()
                img, detail = processor.frame(x)
                ms = 1000 * (perf_counter() - t)
                yield [n, j, ms, clip, peak, p.RANGES[idx], sep, d, *a]


if __name__ == "__main__":
    with (p.m.OUT / f"coherent_speed{p.SUFFIX}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ping",
                "repeat",
                "ms",
                "clip",
                "streak_db",
                "selected_m",
                "sep_m",
                "profile_db",
                "el1",
                "el2",
            ]
        )
        w.writerows(benchmark())
