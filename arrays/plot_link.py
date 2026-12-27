"""Render the 40 m power tradeoff using archived paired trials."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(name):
    with Path(f"results/link_{name}.csv").open() as f:
        return list(csv.DictReader(f))


repeat = load("repeat")
stress = load("stress")
fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
for ax, rows, case, field, title, ylabel, limits in [
    (
        axes[0],
        repeat,
        "same",
        "both_pct",
        "Reference · two correct depths",
        "Trials within 20 cm (%)",
        (80, 100),
    ),
    (
        axes[1],
        repeat,
        "flat",
        "pair_pct",
        "Reference · flat bed",
        "False pairs (%)",
        (0, 6),
    ),
    (
        axes[2],
        stress,
        "same",
        "both_pct",
        "Combined adverse conditions",
        "Trials within 20 cm (%)",
        (0, 100),
    ),
]:
    for name, c in [("A", "#006b61"), ("B", "#bc510e")]:
        keep = [r for r in rows if r["design"] == name and r["case"] == case]
        x = [int(float(r["pulse_w"])) for r in keep]
        y = [float(r[field]) for r in keep]
        ax.plot(x, y, "o-", label=f"Design {name}", color=c, lw=2, ms=5)
    ax.set_xticks(x)
    ax.set_ylim(*limits)
    ax.set_xlabel("Electrical power during pulse (W)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, weight="bold", loc="left", pad=9)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    if case == "same":
        ax.axhline(90, ls="--", color="#5f7085", lw=1)
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False
)
fig.text(
    0.045,
    0.025,
    "40 m simulation  •  1 ms pulse  •  −55 dB target  •  4,096 trials per reference point and 1,024 per adverse point. Vertical scales differ.",
    color="#405266",
)
fig.tight_layout(rect=(0, 0.08, 1, 0.91))
fig.savefig("results/link.png", dpi=150)
