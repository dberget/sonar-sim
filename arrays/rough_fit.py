"""Test a software-only update on fresh rough-rock scenes."""

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import adaptive as a
from transfer import job

splits = [
    range(start, start + n, 16)
    for start, n in [(310000, 384), (320000, 256), (330000, 320)]
]


def read(name, seeds):
    rows = []
    for i in seeds:
        with np.load(a.ROOT / f"{name}_rough_{i}.npz") as z:
            rows.append((z["x"], z["fixed"], z["truth"]))
    return tuple(np.concatenate(x) for x in zip(*rows))


def score():
    from adaptive_score import load, predict, rates, train, wilson

    with open("results/rough_fit.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "mode",
                "fit",
                "n",
                "cut",
                "localized",
                "hits",
                "false",
                "hit_lo_pct",
                "hit_hi_pct",
                "false_lo_pct",
                "false_hi_pct",
            ]
        )
        for name in "AB":
            fit, cal, test = [read(name, s) for s in splits]
            for kind, data in [("facets", load(name, "fit")), ("rough", fit)]:
                model = train(data)
                cut = np.quantile(
                    predict(model, cal)["adaptive"][::2, 0], 0.97, method="higher"
                )
                good, det, fp = rates(predict(model, test)["adaptive"], test[2], cut)
                row = [
                    name,
                    kind,
                    len(det),
                    cut,
                    good.sum(),
                    det.sum(),
                    fp.sum(),
                    *wilson(det),
                    *wilson(fp),
                ]
                print(*row)
                out.writerow(row)


if __name__ == "__main__":
    assert a.SPAN == 320
    a.ROOT.mkdir(exist_ok=True)
    todo = [
        (name, i)
        for seeds in splits
        for i in seeds
        for name in "AB"
        if not (a.ROOT / f"{name}_rough_{i}.npz").exists()
    ]
    with ProcessPoolExecutor(max_workers=5, initializer=a.configure) as pool:
        for i, _ in enumerate(pool.map(job, todo)):
            print(i + 1, len(todo))
    score()
