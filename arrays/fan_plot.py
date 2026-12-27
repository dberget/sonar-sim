"""Plot the held-out rates and their conditional 95% Wilson intervals."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def plot():
    with open("results/fan_test.csv") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.22, wspace=0.25)
    fig.text(
        0.05,
        0.91,
        "Finding a moving fish beside a rough boulder at 40 m",
        fontsize=16,
        weight="bold",
        color="#11283e",
    )
    fig.text(
        0.05,
        0.845,
        "Five alternating transmissions  /  384 paired scenes  /  combined detector at the stricter cutoff",
        fontsize=10,
        color="#38516a",
    )
    for ax, (label, metric, lower, upper, target) in zip(
        axes,
        [
            ("Correctly located fish", "detection", "lo", "hi", 90),
            ("Blank windows with a false alarm", "false_pct", "fp_lo", "fp_hi", 5),
        ],
    ):
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
        ax.axhline(target, ls="--", lw=1, color="#b75528")
        ax.set_ylim(
            0,
            105
            if target == 90
            else 1.1
            * max(8, max(float(r[upper]) for r in rows if r["method"] == "conservative")),
        )
        for name, dx, color in [("A", -0.1, "#235597"), ("B", 0.1, "#008571")]:
            rr = [r for r in rows if r["method"] == "conservative" and r["design"] == name]
            p, lo, hi = [
                np.array([float(r[k]) for r in rr]) for k in (metric, lower, upper)
            ]
            ax.errorbar(
                np.arange(3) + dx,
                p,
                yerr=np.maximum([p - lo, hi - p], 0),
                fmt="o",
                capsize=4,
                color=color,
                label="Design " + name,
            )
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xticks(range(3), ["8 mJ", "40 mJ", "160 mJ"])
        ax.set_xlim(-0.45, 2.45)
        ax.grid(axis="y", alpha=0.17)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.text(
        0.05,
        0.055,
        "Burst energy and receiver headroom increase together. Bars show 95% Wilson intervals. Dashed lines mark the targets.",
        fontsize=9,
        color="#38516a",
    )
    fig.savefig("results/fan.png", dpi=165)


if __name__ == "__main__":
    plot()
