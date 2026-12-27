"""Stress the frozen detectors with visible, rough spherical rock faces."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import adaptive as a


def job(item):
    name, first = item
    path = a.ROOT / f"{name}_rough_{first}.npz"
    rows = []
    labels = []
    for seed in range(first, first + 16):
        bed, fish, noise, truth = a.simulate(seed, name, rough=True)
        labels.append(truth)
        for x in (bed, bed + fish):
            rows.append(a.adaptive(x, noise))
    np.savez(path, x=rows, truth=labels, fixed=[])


if __name__ == "__main__":
    assert a.SPAN == 320
    todo = [
        (name, seed)
        for seed in range(270000, 270192, 16)
        for name in ("simple", "A", "B")
    ]
    with ProcessPoolExecutor(max_workers=3, initializer=a.configure) as pool:
        for i, _ in enumerate(pool.map(job, todo)):
            print(i + 1, len(todo), flush=True)
