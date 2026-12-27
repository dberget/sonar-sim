"""Coherent replay on the same randomized angular sector and 3 m acquisition block."""

import csv

import numpy as np

import ping468 as p
from coherent468 import Fit, acquire, align, clean, combine, selector
from joint_holdout import HOLD
from live468 import INDEX, peaks, spectrum
from test_elements468 import target
from transmit468 import SIGMA, weight


def echo(r, el, az, phase, t):
    row = p.sources(target(r, el, az), p.RPM)[0]
    lr = np.linalg.norm(row[:3] - p.ARR, axis=1)
    tau = (lr + r) / p.C
    amp = (row[4] + 1j * row[5]) * r / lr * np.exp(1j * (phase - 2 * np.pi * p.F * tau))
    return amp[:, None] * np.exp(-0.5 * ((t - tau[:, None]) / p.SIG) ** 2)


def trials(
    reps=40, seed=81237, fresh=False, stress=False, center_only=False, spacing=False
):
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero((p.RANGES >= 28) & (p.RANGES < 31))
    t = INDEX[ids] / p.FS
    rs = p.RANGES[ids]
    mat = selector(rs.mean(), center_only)
    g = 8192 * (t * p.C / 20) ** 2
    solver = Fit(rs.mean(), center_only)
    match = align(rs.mean())
    folder = HOLD if fresh else p.CACHE
    cal = np.random.default_rng(2915)
    gain = (
        p.GAIN
        if not fresh
        else 10 ** (cal.normal(0, 0.1, 468) / 20)
        * np.exp(1j * np.deg2rad(cal.normal(0, 0.8, 468)))
    )
    for n in p.STEPS:
        lake = np.load(folder / f"lake{n}.npy", mmap_mode="r")[:, INDEX[ids]]
        for _ in range(reps):
            az = rng.uniform(-6, 6)
            el = rng.uniform(4, 8)
            ph = rng.uniform(0, 2 * np.pi, 2)
            r = p.R if not stress else rng.uniform(28.5, 30.8)
            delta = rng.uniform(-1, 1) if stress else 0.0
            ratio = 10 ** (-rng.uniform(0, 3) / 20) if stress else 1.0
            dist = rng.uniform(0.21, 0.61) if spacing else p.D
            offset = np.rad2deg(dist / (2 * r))
            pair = echo(r, el - offset, az, ph[0], t) + ratio * echo(
                r, el + offset, az + delta, ph[1], t
            )
            single = echo(r, el, az, ph[0], t)
            noise = rng.normal(size=lake.shape) + 1j * rng.normal(size=lake.shape)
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
                got = found = split = music = False
                best = np.nan
                for i in acquire(x, rs, mat):
                    a, d = solver.estimate(x[:, i])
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
                    if near and count == 2 and not center_only:
                        y = combine(clean(x[:, i], solver.u), match)
                        ma, md = peaks(spectrum(y, rs[i]))
                        music |= (
                            md >= 3
                            and abs(np.deg2rad(ma[1] - ma[0]) * rs[i] - p.D) < 0.07
                            and abs(ma.mean() - el) < 0.45
                        )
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
                    int(music),
                    best,
                    dist,
                ]


if __name__ == "__main__":
    import sys

    mode = sys.argv[1]
    assert mode in ("baseline", "fresh", "stress", "center", "spacing")
    with (p.m.OUT / f"coherent_{mode}{p.SUFFIX}.csv").open("w") as f:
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
                "music_hit",
                "separation_m",
                "actual_m",
            ]
        )
        w.writerows(
            trials(
                40,
                {
                    "baseline": 81237,
                    "fresh": 58327,
                    "stress": 13417,
                    "center": 58327,
                    "spacing": 75127,
                }[mode],
                mode != "baseline",
                mode == "stress",
                mode == "center",
                mode == "spacing",
            )
        )
