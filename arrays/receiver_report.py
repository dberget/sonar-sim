"""Verify matching scenes and summarize the 180 x 32 mm receiver sweep."""

import csv

import numpy as np

from elements468 import OUT

COUNTS = (64, 96, 128, 192, 208, 224, 256, 384, 468)


def read(n, mode):
    tag = f"@{n}" if n != 468 else ""
    path = OUT / f"sun180x32{tag}_{mode}.csv"
    return np.genfromtxt(path, delimiter=",", names=True) if path.exists() else None


def summarize():
    reference = {}
    for n in COUNTS:
        for mode in ("final", "final_dual", "holdout_dual"):
            a = read(n, mode)
            if a is None:
                continue
            key = mode.split("_")[0]
            assert len(a) == (5500 if key == "final" else 3300)
            base = reference.setdefault(key, a)
            for col in a.dtype.names[:10]:
                np.testing.assert_array_equal(a[col], base[col])
            row = {"receivers": n, "mode": mode}
            for t in (45, 55):
                x = a[(a["count"] == 2) & (a["ts_db"] == -t)]
                row["pairs_per_strength"] = len(x)
                row[f"hits_{t}"] = int(x["hit"].sum())
                row[f"percent_{t}"] = round(100 * x["hit"].mean(), 2)
            y = a[a["count"] < 2]
            row.update(
                false_splits=int(y["split"].sum()),
                controls=len(y),
                false_percent=round(100 * y["split"].mean(), 2),
            )
            row.update(
                median_ms="",
                p95_ms="",
                max_ms="",
                missed_deadlines="",
                streak_peak_db="",
            )
            if key == "final" and n in (208, 224, 256):
                d = read(n, mode.replace("final", "speed"))
                if d is not None:
                    assert len(d) == 66
                    mid, high, peak = np.percentile(d["ms"], [50, 95, 100])
                    row.update(
                        median_ms=round(mid, 2),
                        p95_ms=round(high, 2),
                        max_ms=round(peak, 2),
                        missed_deadlines=int(sum(d["ms"] > 1000 / 15)),
                        streak_peak_db=round(d["streak_db"].max(), 2),
                    )
            yield row


if __name__ == "__main__":
    rows = list(summarize())
    with (OUT / "receiver_counts.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
