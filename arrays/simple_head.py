"""Use one receive element per row. Compare one drive vs two on paired scenes."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import adaptive as a


def job(args):
    split, start = args
    modes = {
        "dual": (False, a.LIMIT),
        "single": (True, a.LIMIT),
        "headroom": (True, a.LIMIT * 3.16),
    }
    allx = {k: [] for k in modes}
    labels = []
    for seed in range(start, start + 32):
        bed, point, noise, truth = a.simulate(seed, "simple")
        labels.append(truth)
        for k, (single, limit) in modes.items():
            for x in (bed, bed + point):
                allx[k].append(a.adaptive(x, noise, single=single, limit=limit))
    for k, x in allx.items():
        np.savez(
            a.ROOT / f"{k}_{split}_{start}.npz",
            x=np.stack(x),
            fixed=[],
            truth=np.stack(labels),
        )


if __name__ == "__main__":
    assert a.SPAN == 320
    todo = [
        (key, seed + i)
        for key, (seed, n) in a.SPLITS.items()
        if key != "tune"
        for i in range(0, n, 32)
    ]
    with ProcessPoolExecutor(max_workers=5, initializer=a.configure) as pool:
        for i, _ in enumerate(pool.map(job, todo)):
            print(i + 1, len(todo), flush=True)
