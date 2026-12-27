"""Paired adjacent rotating pings, retaining only measurement-level estimates."""

import csv
import sys

import numpy as np

import ping468 as p
from coherent468 import AZ, EL
from live468 import INDEX
from multifocus import make_fit
from sun_trials import echo
from sunflower468 import cache, geometry
from transmit468 import ALTERNATE, SIGMA, weight


def capture(nrx, reps, holdout=False, shoal=False):
    width = f"180x32@{nrx}"
    arr = geometry(width)
    idx = np.flatnonzero((p.RANGES >= 28) & (p.RANGES < 31))
    rs = p.RANGES[idx]
    t = INDEX[idx] / p.FS
    g = 8192 * (t * p.C / 20) ** 2
    fit = make_fit(rs, arr, "dual")
    folder = cache(width, 35017 if holdout else 92761)
    if shoal:
        folder = folder / "shoal"
    rng = np.random.default_rng(462857 if holdout else 34813)
    cal = np.random.default_rng(49735 if holdout else 61758)
    gain = (
        10 ** (cal.normal(0, 0.1, 468) / 20)
        * np.exp(1j * np.deg2rad(cal.normal(0, 0.8, 468)))
    )[:nrx]
    noisegen = np.random.default_rng((16727 if holdout else 7821) + int(ALTERNATE))
    truth = []
    output = []
    for n in range(-4, 6):
        lake = [
            np.load(folder / f"lake{i}.npy", mmap_mode="r")[:, INDEX[idx]]
            for i in [n - 1, n]
        ]
        for j in range(reps):
            az = rng.uniform(-6, 6)
            el = rng.uniform(4, 8)
            r = rng.uniform(28.5, 30.8)
            delta = rng.uniform(-1, 1)
            ratio = 10 ** (-rng.uniform(0, 3) / 20)
            phases = rng.uniform(0, 2 * np.pi, 2)
            # Shared translation of both echoes between the pings.
            vr, vz, vx = rng.uniform([-0.65, -0.3, -0.4], [0.65, 0.3, 0.4])
            for step, dt in enumerate([-1 / 15, 0.0]):
                rr = r + vr * dt
                aa = az + np.rad2deg(vx * dt / r) - 6 * p.RPM * dt
                ee = el + np.rad2deg(vz * dt / r)
                half = np.rad2deg(p.D / (2 * rr))
                pair = echo(rr, ee - half, aa, phases[0], t, arr) + ratio * echo(
                    rr, ee + half, aa + delta, phases[1], t, arr
                )
                single = echo(rr, ee, aa, phases[0], t, arr)
                noise = noisegen.normal(size=pair.shape) + 1j * noisegen.normal(
                    size=pair.shape
                )
                for count, ts in [(0, -55), (1, -45), (1, -55), (2, -45), (2, -55)]:
                    iq = (
                        (
                            lake[step]
                            + weight(ts) * (pair if count == 2 else count * single)
                        )
                        * gain[:, None]
                        + noise * SIGMA
                    ) * g
                    x = (
                        (
                            np.rint(iq.real).clip(-2048, 2047)
                            + 1j * np.rint(iq.imag).clip(-2048, 2047)
                        )
                        / g
                    ).astype("F")
                    estimates = np.full((3, 5), np.nan)
                    for k, (i, a, d) in enumerate(fit.run(x)):
                        ia, ie = fit.primary
                        if not np.isfinite(a).all() or d < 3:
                            estimates[k] = [rs[i], EL[ie], AZ[ia], 0, 0]
                        else:
                            estimates[k] = [
                                rs[i],
                                a.mean(),
                                fit.pair_az,
                                np.deg2rad(a[1] - a[0]) * rs[i],
                                d,
                            ]
                    output.append(estimates)
                    truth.append([n, j, count, ts, r, el, az])
    return np.array(truth).reshape(-1, 2, 5, 7), np.array(output).reshape(
        -1, 2, 5, 3, 5
    )


def fuse(previous, current):
    # At most one prior observation per detection. The current ping must
    # supply independent range and bearing support, even for a carried split.
    out = current.copy()
    for row in out:
        dr = abs(previous[:, 0] - row[0])
        de = abs(previous[:, 1] - row[1])
        da = abs(previous[:, 2] - 6 * p.RPM / 15 - row[2])
        for old in previous[
            (dr < 0.09) & (de < 0.55) & (da < 1.5) & (previous[:, 4] >= 3)
        ]:
            if row[4] < 3 or old[4] > 2 * row[4]:
                row[3:] = old[3:]
            elif abs(row[3] - old[3]) < 0.14:
                row[3] = (row[3] + old[3]) / 2
    return out


def report(nrx, suffix=""):
    f = [dict(np.load(p.m.OUT / f"views_{nrx}_{key}{suffix}.npz")) for key in "AB"]
    assert np.array_equal(f[0]["truth"], f[1]["truth"])
    truth = f[0]["truth"]
    with (p.m.OUT / f"views_{nrx}{suffix}.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "ping", "draw", "count", "strength", "hit", "split"])
        for name in ["A", "B", "AA", "BB", "AB", "BA"]:
            for i, records in enumerate(truth):
                for k, (n, j, count, ts, r, el, az) in enumerate(records[1]):
                    switch = name in ("AB", "BA")
                    b = int(name[0] == "B") ^ (int(n % 2) if switch else 0)
                    now = f[b]["meas"][i, 1, k]
                    if len(name) == 2:
                        prev = f[1 - b if switch else b]["meas"][i, 0, k]
                        now = fuse(prev, now)
                    hit = np.any(
                        (abs(now[:, 0] - r) < 0.1)
                        & (abs(now[:, 1] - el) < 0.45)
                        & (abs(now[:, 3] - p.D) < 0.07)
                        & (now[:, 4] >= 3)
                    )
                    split = np.any(
                        (now[:, 3] > 0.2) & (now[:, 3] < 0.6) & (now[:, 4] >= 3)
                    )
                    writer.writerow(
                        [
                            name,
                            int(n),
                            int(j),
                            int(count),
                            int(ts),
                            int(hit),
                            int(split),
                        ]
                    )


if __name__ == "__main__":
    n = int(sys.argv[1])
    shoal = sys.argv[3:] == ["shoal"]
    holdout = shoal or sys.argv[3:] == ["holdout"]
    suffix = "_shoal" if shoal else "_holdout" if holdout else ""
    if sys.argv[2] == "report":
        report(n, suffix)
    else:
        if shoal:
            from sunflower468 import simulate

            simulate(f"180x32@{n}", 35017, True)
        truth, meas = capture(n, int(sys.argv[2]), holdout, shoal)
        np.savez(
            p.m.OUT / f"views_{n}_{'B' if ALTERNATE else 'A'}{suffix}.npz",
            truth=truth,
            meas=meas,
        )
