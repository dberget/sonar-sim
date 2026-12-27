"""Coherent replay on the same randomized angular sector and 3 m acquisition block."""

import csv

import numpy as np

import ping468 as p
from live468 import INDEX
from sunflower468 import cache, geometry
from test_elements468 import target
from transmit468 import SIGMA, weight


def echo(r, el, az, phase, t, arr):
    row = p.sources(target(r, el, az), p.RPM)[0]
    lr = np.linalg.norm(row[:3] - arr, axis=1)
    tau = (lr + r) / p.C
    amp = (row[4] + 1j * row[5]) * r / lr * np.exp(1j * (phase - 2 * np.pi * p.F * tau))
    return amp[:, None] * np.exp(-0.5 * ((t - tau[:, None]) / p.SIG) ** 2)


def trials(
    width,
    reps=40,
    seed=13417,
    holdout=False,
    spacing=False,
    final=False,
    strategy="standard",
):
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero((p.RANGES >= 28) & (p.RANGES < 31))
    t = INDEX[ids] / p.FS
    rs = p.RANGES[ids]
    arr = geometry(width)
    from multifocus import make_fit

    search = make_fit(rs, arr, strategy)
    g = 8192 * (t * p.C / 20) ** 2

    folder = cache(width, 92761 if final else 35017 if holdout else 785213)
    cal = np.random.default_rng(61758 if final else 49735 if holdout else 2915)
    # Keep the original 468-channel RNG stream for all smaller arrays.
    channels = max(len(arr), 468)
    gain = (
        10 ** (cal.normal(0, 0.1, channels) / 20)
        * np.exp(1j * np.deg2rad(cal.normal(0, 0.8, channels)))
    )[: len(arr)]
    extra = np.random.default_rng(seed + 1)
    for n in p.STEPS:
        lake = np.load(folder / f"lake{n}.npy", mmap_mode="r")[:, INDEX[ids]]
        for _ in range(reps):
            az = rng.uniform(-6, 6)
            el = rng.uniform(4, 8)
            ph = rng.uniform(0, 2 * np.pi, 2)
            r = rng.uniform(28.5, 30.8)
            delta = rng.uniform(-1, 1)
            ratio = 10 ** (-rng.uniform(0, 3) / 20)
            dist = rng.uniform(0.21, 0.61) if spacing else p.D
            offset = np.rad2deg(dist / (2 * r))
            pair = echo(r, el - offset, az, ph[0], t, arr) + ratio * echo(
                r, el + offset, az + delta, ph[1], t, arr
            )
            single = echo(r, el, az, ph[0], t, arr)
            shape = (468, len(ids))
            noise = (rng.normal(size=shape) + 1j * rng.normal(size=shape))[: len(arr)]
            if len(arr) > 468:
                shape = (len(arr) - 468, len(ids))
                noise = np.vstack(
                    (noise, extra.normal(size=shape) + 1j * extra.normal(size=shape))
                )
            for count, ts in [(0, -55), (1, -45), (1, -55), (2, -45), (2, -55)]:
                sig = lake + weight(ts) * (pair if count == 2 else count * single)
                x = (sig * gain[:, None] + SIGMA * noise) * g
                x = (
                    (
                        np.rint(x.real).clip(-2048, 2047)
                        + 1j * np.rint(x.imag).clip(-2048, 2047)
                    )
                    / g
                ).astype("F")
                got = found = split = False
                best = np.nan
                for i, a, d in search.run(x):
                    sep = np.deg2rad(a[1] - a[0]) * rs[i]
                    near = abs(rs[i] - r) < 0.1
                    got |= near
                    found |= (
                        near
                        and d >= 3
                        and abs(sep - dist) < 0.07
                        and abs(a.mean() - el) < 0.45
                    )
                    split |= d >= 3 and 0.2 < sep < 0.6
                    if near and d >= 3:
                        best = sep
                yield [
                    n,
                    count,
                    ts,
                    r,
                    az,
                    el,
                    delta,
                    ratio,
                    *ph,
                    int(got),
                    int(found),
                    int(split),
                    best,
                    dist,
                ]


if __name__ == "__main__":
    import sys

    width = sys.argv[1] if not sys.argv[1].isdigit() else int(sys.argv[1])
    mode = sys.argv[3] if len(sys.argv) > 3 else "stress"
    strategy = sys.argv[4] if len(sys.argv) > 4 else "standard"
    suffix = "" if strategy == "standard" else "_" + strategy
    with (p.m.OUT / f"sun{width}_{mode}{suffix}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ping",
                "count",
                "ts_db",
                "range_m",
                "az_deg",
                "el_deg",
                "delta_az",
                "ratio",
                "phase1",
                "phase2",
                "acquired",
                "hit",
                "split",
                "separation_m",
                "actual_m",
            ]
        )
        w.writerows(
            trials(
                width,
                int(sys.argv[2]),
                {
                    "stress": 13417,
                    "holdout": 82016,
                    "spacing": 35734,
                    "quick": 81254,
                    "final": 361720,
                }[mode],
                mode != "stress",
                mode == "spacing",
                mode in ("final", "quick"),
                strategy,
            )
        )
