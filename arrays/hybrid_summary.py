"""Summarize the matched trials. Select the irregular layout by pass count then weak hits."""

import csv
from pathlib import Path

from hybrid_geometry import DESIGNS
from random_lakes import KINDS

ROOT = Path(__file__).parent / "results"
OUT = ROOT / "hybrid"


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(r[k] for k in ("kind", "seed", "draw", "count", "ts"))


def baseline(folder):
    return [
        r
        for i in range(4)
        for r in read(folder / f"visible_trials_{i}.csv")
        if r["method"] == "gated_AA"
    ]


def summarize(rows):
    assert len(rows) == len({key(r) for r in rows}) == 1950
    for kind in (*KINDS, "all"):
        d = [r for r in rows if kind == "all" or r["kind"] == kind]
        groups = [
            [r for r in d if r["count"] == "2" and int(r["ts"]) == ts]
            for ts in (-45, -55)
        ]
        controls = [r for r in d if int(r["count"]) < 2]
        n = 390 if kind == "all" else 30
        assert [len(v) for v in [*groups, controls]] == [n, n, n * 3]
        a, b = [sum(int(r["hit"]) for r in group) for group in groups]
        c = sum(int(r["pairs"]) > 0 for r in controls)
        yield [
            kind,
            n,
            a,
            b,
            len(controls),
            c,
            round(100 * a / n, 2),
            round(100 * b / n, 2),
            round(100 * c / (3 * n), 2),
            int(min(a, b) > 0.9 * n and c < 0.15 * n),
        ]


def report(stage, layouts):
    data = {}
    if stage == "screen":
        data = {
            "regular146": baseline(ROOT / "original468"),
            "sunflower": baseline(ROOT),
        }
    reference = None
    for name in layouts:
        rows = [
            r
            for f in sorted((OUT / name / stage).glob("trials_*.csv"))
            for r in read(f)
        ]
        draws = {key(r): (r["r"], r["az"], r["el"]) for r in rows}
        if reference is None:
            reference = draws
        assert draws == reference
        data[name] = rows
    scores = {}
    with (OUT / f"{stage}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "layout",
                "lake",
                "pairs_each",
                "hits45",
                "hits55",
                "controls",
                "false",
                "pct45",
                "pct55",
                "false_pct",
                "pass",
            ]
        )
        for name, rows in data.items():
            assert {key(r) for r in rows} == set(reference)
            summary = list(summarize(rows))
            for row in summary:
                w.writerow([name, *row])
            n = sum(row[-1] for row in summary[:-1])
            r = summary[-1]
            if name in DESIGNS and DESIGNS[name][2] != "regular":
                scores[name] = (n, r[3], -r[5], r[2])
            print(stage, name, n, r[6:9])
    return max(scores, key=scores.get)


if __name__ == "__main__":
    import sys

    winner = report("screen", [key for key in DESIGNS if key != "regular146"])
    (OUT / "selected.txt").write_text(winner + "\n")
    if "fresh" in sys.argv:
        report("fresh", [winner, "regular146"])
