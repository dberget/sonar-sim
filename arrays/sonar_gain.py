"""Manual gain applied to fixed reference power, independent of scene or truth."""

import csv
import sys

import numpy as np
from scipy.ndimage import maximum_filter

from lake_sweep import IMAGE_OUT
from sonar_images import EL, KINDS, SEEDS, load, p, render, rs

GAINS = np.arange(-12, 19, 2)
REF = {"overview": 2e-9, "adaptive": 0.004, "gated_AB": 0.004, "gated_AA": 0.004}


def sweep(image, mode, r, e):
    ceiling = REF[mode] * 10.0 ** (-GAINS / 10)
    floor = ceiling * 10 ** (-1.2)
    y, x = np.nonzero((image == maximum_filter(image, (5, 5))) & (image > floor.min()))
    hit = np.zeros(len(GAINS), bool)
    found = hit.copy()
    l, h = np.where(
        (abs(x[:, None] - x) <= 2)
        & (y[None, :] - y[:, None] >= 7)
        & (y[None, :] - y[:, None] <= 26)
    )
    for i, j in zip(l, h):
        k = (x[i] + x[j]) // 2
        sep = np.deg2rad(EL[y[j]] - EL[y[i]]) * rs[k]
        if not 0.2 < sep < 0.6:
            continue
        line = image[y[i] : y[j] + 1, k]
        peak = np.minimum(ceiling, min(line[0], line[-1]))
        ok = (peak >= floor) & (peak >= 10**0.3 * line.min())
        found |= ok
        d = np.deg2rad(EL[y[[i, j]]] - e) * r
        if (
            abs(rs[k] - r) < 0.1
            and abs(d[1] - d[0] - p.D) < 0.07
            and abs(d[0] + p.D / 2) < 0.1
            and abs(d[1] - p.D / 2) < 0.1
        ):
            hit |= ok
    return hit, found


def run(start, step):
    with (IMAGE_OUT / f"manual_{start}.csv").open("w") as file:
        w = csv.writer(file)
        for k, kind in enumerate(KINDS):
            if k % step != start:
                continue
            tally = {mode: np.zeros((len(GAINS), 3), int) for mode in REF}
            for seed in range(96000 + k * 100, 96000 + k * 100 + SEEDS):
                data = load(kind, seed)
                for n, (_, count, ts, r, _, e) in enumerate(data[0]["cases"]):
                    images = render(data, n)
                    for mode in REF:
                        hit, fp = sweep(images[mode], mode, r, e)
                        if count == 2:
                            tally[mode][:, int(ts == -55)] += hit
                        else:
                            tally[mode][:, 2] += fp
            for mode, a in tally.items():
                for gain, row in zip(GAINS, a):
                    w.writerow([kind, mode, gain, *row])
            file.flush()
            print(kind, flush=True)


def report():
    with (IMAGE_OUT / "manual_gain.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "kind",
                "method",
                "gain_db",
                "hits45",
                "hits55",
                "false",
                "pct45",
                "pct55",
                "false_pct",
            ]
        )
        totals = {}
        for i in range(4):
            with (IMAGE_OUT / f"manual_{i}.csv").open() as file:
                for k, m, g, *v in csv.reader(file):
                    a = np.array(v, int)
                    totals[m, int(g)] = totals.get((m, int(g)), 0) + a
                    w.writerow([k, m, g, *v, *np.round(100 * a / [30, 30, 90], 2)])
        for (m, g), a in totals.items():
            w.writerow(["all", m, g, *a, *np.round(100 * a / [390, 390, 1170], 2)])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]), 4)
    else:
        report()
