"""Paired development check of changing only drive or only clipping threshold."""

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import adaptive as a
from fan import acquire, load, process
from fan_capture import SPLITS


def run(args):
    name, seed = args
    raw, truth = load(name, seed)
    rows = []
    for e, limit in [(8, 4), (40, 0.25), (160, 0.25), (160, 1.12)]:
        pair = acquire(raw, seed, e, limit)
        peak = [process(y, name, 0.22, False)[0][-1] for y, _ in pair]
        hit = np.all(abs(np.array(peak[1][1:]) - truth[:2]) <= [0.01, 0.20])
        rows.append(
            [name, seed, e, limit, pair[0][1], peak[0][0], peak[1][0], int(hit)]
        )
    return rows


if __name__ == "__main__":
    assert a.SPAN == 320
    start, n = SPLITS["dev"]
    with (
        ProcessPoolExecutor(max_workers=2, initializer=a.configure) as pool,
        open("results/fan_controls.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            ["design", "seed", "mJ", "limit", "clip", "blank", "score", "localized"]
        )
        for rows in pool.map(
            run, [(name, s) for s in range(start, start + n) for name in "AB"]
        ):
            writer.writerows(rows)
