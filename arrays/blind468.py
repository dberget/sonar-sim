"""Fast replay on the receive strip, refreshing all samples used by each candidate."""

import csv

import numpy as np

import ping468 as p
from live468 import INDEX, A, bank, peaks, spectrum
from test_elements468 import target
from transmit468 import SIGMA, weight


def echo(r, el, az, phase, t):
    row = p.sources(target(r, el, az), p.RPM)[0]
    lr = np.linalg.norm(row[:3] - p.ARR[p.MIDDLE], axis=1)
    tau = (lr + r) / p.C
    amp = (row[4] + 1j * row[5]) * r / lr * np.exp(1j * (phase - 2 * np.pi * p.F * tau))
    return amp[:, None] * np.exp(-0.5 * ((t - tau[:, None]) / p.SIG) ** 2)


def trials(reps=40, seed=81237):
    rng = np.random.default_rng(seed)
    # Same two candidates per 3 m block as the live scanner. Score both,
    # including failures to acquire. Other blocks are left unchanged.
    ids = np.flatnonzero((p.RANGES >= 28) & (p.RANGES < 31))
    t = INDEX[ids] / p.FS
    rs = p.RANGES[ids]
    sector = (A >= 2) & (A <= 10)
    kernels = []
    for i, j, b in bank(False):
        ix = np.flatnonzero((ids >= i) & (ids < j))
        if len(ix):
            kernels.append((slice(ix.min(), ix.max() + 1), b[sector]))
    g = 8192 * (t * p.C / 20) ** 2
    for n in p.STEPS:
        lake = np.load(p.CACHE / f"lake{n}.npy", mmap_mode="r")[p.MIDDLE][:, INDEX[ids]]
        for _ in range(reps):
            az = rng.uniform(-6, 6)
            el = rng.uniform(4, 8)
            ph = rng.uniform(0, 2 * np.pi, 2)
            r = p.R
            offset = np.rad2deg(p.D / (2 * r))
            pair = echo(r, el - offset, az, ph[0], t) + echo(
                r, el + offset, az, ph[1], t
            )
            single = echo(r, el, az, ph[0], t)
            noise = rng.normal(size=lake.shape) + 1j * rng.normal(size=lake.shape)
            for count, strength, sigma in [(0, 0, SIGMA), (1, 0.025, SIGMA)] + [
                (2, weight(ts), SIGMA) for ts in [-30, -35, -40, -45, -55]
            ]:
                sig = lake + strength * (pair if count == 2 else single)
                x = (sig * p.GAIN[p.MIDDLE, None] + sigma * noise) * g
                x = (
                    (
                        np.rint(x.real).clip(-2048, 2047)
                        + 1j * np.rint(x.imag).clip(-2048, 2047)
                    )
                    / g
                ).astype("F")
                score = np.empty(len(ids))
                for sl, b in kernels:
                    score[sl] = (abs(b @ x[:, sl]) ** 2).max(0) * rs[sl] ** 2
                hit = split = acquired = False
                for _ in range(2):
                    i = score.argmax()
                    score[abs(i - np.arange(len(ids))) < 10] = -1
                    ang, dip = peaks(spectrum(x[:, i], rs[i]))
                    sep = np.deg2rad(ang[1] - ang[0]) * rs[i]
                    acquired |= abs(rs[i] - r) < 0.10
                    hit |= (
                        abs(rs[i] - r) < 0.10
                        and dip >= 3
                        and abs(sep - p.D) < 0.07
                        and abs(ang.mean() - el) < 0.45
                    )
                    split |= dip >= 3 and 0.2 < sep < 0.6
                yield [
                    n,
                    count,
                    strength,
                    sigma,
                    az,
                    el,
                    *ph,
                    int(acquired),
                    int(hit),
                    int(split),
                ]


if __name__ == "__main__":
    with (p.m.OUT / f"blind468{p.SUFFIX}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ping",
                "count",
                "strength",
                "noise",
                "azimuth",
                "elevation",
                "phase1",
                "phase2",
                "acquired",
                "hit",
                "split",
            ]
        )
        w.writerows(trials())
