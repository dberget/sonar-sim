"""Rebuild the comparison from the independent fallback experiment."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results/chirp_guard.csv") as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
for ax, label, name in zip(
    axes,
    ["A", "B", "B3"],
    ["A   1 × 6   /   24 cm", "B   2 × 6   /   36 cm", "B   3 × 4   /   48 cm"],
):
    for method, column, color, title, style in [
        ("legacy", "success_pct", "#7d8491", "Original bottom", "--"),
        ("150k-5-one", "success_pct", "#3174c3", "One angle", "-"),
        ("150k-5-guard", "success_pct", "#008467", "Joint with fallback", "-"),
        ("150k-5-guard", "both_pct", "#d06b23", "Both echoes correct", ":"),
    ]:
        data = [
            d
            for d in rows
            if d["design"] == label
            and d["case"] == "same"
            and d["keep"] == "all"
            and d["method"] == method
        ]
        assert len(data) == 4
        ax.plot(
            [int(d["range_m"]) for d in data],
            [float(d[column]) for d in data],
            linestyle=style,
            color=color,
            marker="o",
            markersize=4,
            lw=2,
            label=title,
        )
    ax.set_xticks([10, 20, 25, 40])
    ax.set_ylim(-4, 105)
    ax.set_xlabel("Slant range (m)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(name, loc="left", weight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Within 20 cm (% of all trials)")
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False
)
fig.text(
    0.045,
    0.025,
    "1,024 simulated cells per range, second echo 1 m above the bed at the same range. New methods use a 150 kHz sweep in five bands.",
    color="#475569",
)
fig.tight_layout(rect=(0, 0.07, 1, 0.90))
fig.savefig("results/chirp.png", dpi=160)
