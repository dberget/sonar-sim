import csv
import os
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).parent / "results"
if os.environ.get("SONAR_LAYOUT") == "original468":
    OUT = OUT / "original468"


def report(parts=4):
    rows = defaultdict(lambda: [0] * 6)
    seen = set()
    for i in range(parts):
        with (OUT / f"visible_trials_{i}.csv").open() as file:
            for r in csv.DictReader(file):
                key = tuple(list(r.values())[:6])
                assert key not in seen
                seen.add(key)
                bucket = (0 if r["ts"] == "-45" else 1) if r["count"] == "2" else 2
                for scene in [r["kind"], "all"]:
                    row = rows[scene, r["method"]]
                    row[bucket] += (
                        int(r["hit"]) if bucket < 2 else int(int(r["pairs"]) > 0)
                    )
                    row[bucket + 3] += 1
    with (OUT / "visible_summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "kind",
                "method",
                "hits45",
                "hits55",
                "false",
                "n45",
                "n55",
                "controls",
                "pct45",
                "pct55",
                "false_pct",
                "pass",
            ]
        )
        for (kind, mode), row in sorted(rows.items()):
            assert row[3:] == ([30, 30, 90] if kind != "all" else [390, 390, 1170])
            rates = [round(100 * a / b, 2) for a, b in zip(row[:3], row[3:])]
            w.writerow(
                [kind, mode, *row, *rates, int(min(rates[:2]) > 90 and rates[2] < 5)]
            )
            if kind == "all" or mode == "AB_combined":
                print(kind, mode, rates)


if __name__ == "__main__":
    report()
