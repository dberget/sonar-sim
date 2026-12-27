"""Compare hardware controls with separately fitted, frozen detectors."""

import csv

import numpy as np

from adaptive import SPAN
from adaptive_score import ROOT, load, predict, rates, train, wilson


def rough(name):
    chunks = []
    for i in range(270000, 270192, 16):
        with np.load(ROOT / f"{name}_rough_{i}.npz") as z:
            chunks.append((z["x"], z["fixed"], z["truth"]))
    return tuple(np.concatenate(x) for x in zip(*chunks))


def compare():
    assert SPAN == 320
    with open("results/software.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "mode",
                "scene",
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
        for mode in ["A", "B", "dual", "single", "headroom"]:
            model = train(load(mode, "fit"))
            cut = np.quantile(
                predict(model, load(mode, "cal"))["adaptive"][::2, 0],
                0.97,
                method="higher",
            )
            ds = load(mode, "test")
            cases = {"facets": ds}
            if mode in ("dual", "A", "B"):
                other = rough("simple" if mode == "dual" else mode)
                np.testing.assert_array_equal(ds[2][:192], other[2])
                cases.update(paired=(ds[0][:384], [], ds[2][:192]), rough=other)
            for name, data in cases.items():
                good, det, fp = rates(predict(model, data)["adaptive"], data[2], cut)
                row = [
                    mode,
                    name,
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
    compare()
