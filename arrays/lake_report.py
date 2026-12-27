"""Join held-out trial pairs and local image measurements."""

import csv

import numpy as np

from elements468 import OUT
from random_lakes import KINDS


def read(name):
    return np.genfromtxt(
        OUT / name, delimiter=",", names=True, dtype=None, encoding=None
    )


def report(parts=4):
    d = np.concatenate([read(f"lakes_valid_{i}.csv") for i in range(parts)])
    pic = read("lake_picture.csv")
    key = ["seed", "draw", "count", "ts"]
    pic.sort(order=key)
    assert len(pic) == len(KINDS) * 8 * 15 * 5
    assert len(set(zip(*(pic[k] for k in key)))) == len(pic)
    with (OUT / "lake_summary.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "kind",
                "mode",
                "pairs_each",
                "hits45",
                "hits55",
                "controls",
                "splits",
                "pct45",
                "pct55",
                "false_pct",
                "pass",
            ]
        )
        for mode in ["fixed", "adaptive", "filter_only", "overview", "beam_image"]:
            a = np.sort(
                d[d["mode"] == ("fixed" if mode == "fixed" else "adaptive")], order=key
            )
            for col in key + ["kind", "range", "el"]:
                np.testing.assert_array_equal(a[col], pic[col])
            hit, split = a["hit"], a["split"]
            if mode == "filter_only":
                hit, split = a["rawhit"], a["rawsplit"]
            if mode in ("overview", "beam_image"):
                hit = split = (
                    pic["dip_db" if mode == "overview" else "adaptive_dip_db"] >= 3
                )
            for kind in (*KINDS, "all"):
                mask = (a["kind"] == kind) if kind != "all" else np.ones(len(a), bool)
                pairs = mask & (a["count"] == 2)
                neg = mask & (a["count"] < 2)
                n = pairs.sum() // 2
                assert n == (1560 if kind == "all" else 120) and neg.sum() == 3 * n
                h = [hit[pairs & (a["ts"] == t)].sum() for t in (-45, -55)]
                s = split[neg].sum()
                row = [
                    kind,
                    mode,
                    n,
                    *h,
                    3 * n,
                    s,
                    *[round(100 * x / n, 2) for x in (*h, s / 3)],
                    int(min(h) > 0.9 * n and s < 0.05 * 3 * n),
                ]
                w.writerow(row)
                if kind == "all":
                    print(row)


if __name__ == "__main__":
    report()
