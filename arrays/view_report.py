"""Re-score both starting schedules to separate heading effects from frequency diversity."""

import csv

import numpy as np

from alternating import report
from elements468 import OUT


def rows():
    for n, suffix in [
        (192, ""),
        (208, ""),
        (256, ""),
        (208, "_holdout"),
        (256, "_holdout"),
        (256, "_shoal"),
    ]:
        report(n, suffix)
        d = np.genfromtxt(
            OUT / f"views_{n}{suffix}.csv",
            names=True,
            delimiter=",",
            dtype=None,
            encoding=None,
        )
        for mode in ("A", "B", "AA", "BB", "AB", "BA", "both_orders", "both_repeats"):
            modes = {"both_orders": ["AB", "BA"], "both_repeats": ["AA", "BB"]}.get(
                mode, [mode]
            )
            a = d[np.isin(d["mode"], modes)]
            y = a[a["count"] < 2]
            yield [
                n,
                suffix.strip("_") or "initial",
                mode,
                len(a) // 5,
                *[
                    round(
                        100 * a["hit"][(a["count"] == 2) & (a["strength"] == t)].mean(),
                        3,
                    )
                    for t in [-45, -55]
                ],
                len(y),
                int(y["split"].sum()),
                round(100 * y["split"].mean(), 3),
            ]


if __name__ == "__main__":
    data = list(rows())
    with (OUT / "alternating_summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "receivers",
                "scene",
                "mode",
                "evaluations_per_strength",
                "percent_45",
                "percent_55",
                "controls",
                "false_splits",
                "false_percent",
            ]
        )
        w.writerows(data)

    with (OUT / "candidate_check.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "scene",
                "view",
                "weak_pairs",
                "range_within_10cm",
                "median_candidate_elevation_deg",
            ]
        )
        for key in "AB":
            with np.load(OUT / f"views_256_{key}_holdout.npz") as baseline:
                ref = baseline["truth"]
            for scene in ["holdout", "shoal"]:
                with np.load(OUT / f"views_256_{key}_{scene}.npz") as d:
                    np.testing.assert_array_equal(ref, d["truth"])
                    assert np.all(ref[:, 1, -1, 2:4] == [2, -55])
                    a = d["meas"][:, 1, -1]
                    matched = (abs(a[:, :, 0] - ref[:, 1, -1, 4, None]) < 0.1).any(1)
                    w.writerow(
                        [scene, key, len(a), matched.sum(), np.nanmedian(a[:, :, 1])]
                    )
