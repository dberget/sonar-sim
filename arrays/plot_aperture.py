"""Visualize success at locating both echoes, with all trials counted."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(suffix):
    with open(f"results/aperture{suffix}.csv") as f:
        return [
            row
            for row in csv.DictReader(f)
            if row["method"] == "guard" and row["case"] == "same"
        ]


fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
for ax, data, field, ticks, d, title, xlabel in [
    (
        axs[0],
        read(""),
        "span_mm",
        [40.5, 65, 90, 120, 160, 200],
        25,
        "12 rows · previous solver",
        "Vertical span (mm)",
    ),
    (
        axs[1],
        read("_delay") + read("_delay_small"),
        "rows",
        [6, 8, 10, 12],
        25,
        "120 mm · delay search",
        "Vertical rows",
    ),
    (
        axs[2],
        read("_delay_gain"),
        "gain_db",
        [0, 3, 6, 9, 12],
        40,
        "12 rows · 160 mm · delay search",
        "Assumed SNR gain (dB)",
    ),
]:
    for name, color in [("A", "#006961"), ("B", "#bb5514")]:
        rows = sorted(
            [
                row
                for row in data
                if row["design"] == name
                and int(row["range_m"]) == d
                and (field == "rows" or row["rows"] == "12")
            ],
            key=lambda row: float(row[field]),
        )
        x = [float(row[field]) for row in rows]
        assert x == ticks
        y = [float(row["both_pct"]) for row in rows]
        ax.plot(x, y, "o-", label=name, color=color, lw=2, ms=4)
        ax.fill_between(
            x,
            [float(row["low95"]) for row in rows],
            [float(row["high95"]) for row in rows],
            color=color,
            alpha=0.12,
        )
    ax.set_xticks(ticks, labels=[str(x) for x in ticks])
    ax.set_title(f"{d} m   /   {title}", loc="left", weight="bold", fontsize=11)
    ax.grid(axis="y", alpha=0.18)
    ax.axhline(90, color="#506477", ls="--", lw=1)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-2, 104)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Both depths within 20 cm (%)")
fig.legend(
    *axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False
)
fig.text(
    0.055,
    0.025,
    "Left: 256 centered trials per point. Middle and right: 1,024 trials with random range offsets. Shading shows 95% Wilson intervals.",
    color="#455568",
)
fig.tight_layout(rect=(0, 0.075, 1, 0.91))
fig.savefig("results/aperture.png", dpi=150)
