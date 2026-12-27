"""Compare retained, accurate returns and the simulated beam width."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(name):
    with open(f"results/{name}.csv") as f:
        return list(csv.DictReader(f))


bottom = read("bottom")
profiles = read("profiles")
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
for layout, length, label, color in [
    ("A1x6_6-0.4", "0.24", "A   1×6   24 cm", "#006660"),
    ("B2x6_6-0.4", "0.36", "B   2×6   36 cm", "#3364BA"),
    ("B3x4_4-0.4", "0.48", "B   3×4   48 cm", "#BA5518"),
]:
    for ax, level in zip(axes, ("0", "0.15")):
        rows = [
            d
            for d in bottom
            if d["competitor"] == level
            and d["layout"] == layout
            and d["length_m"] == length
            and d["min_coherence"] == "0.85"
        ]
        ax.plot(
            [float(d["range_m"]) for d in rows],
            [float(d["kept_pct"]) * float(d["within_20cm_pct"]) / 100 for d in rows],
            "o-",
            color=color,
            label=label,
            lw=2,
        )
        ax.set_ylim(0, 105)
        ax.set_ylabel("Kept and within 20 cm (%)")
    p = [
        d
        for d in profiles
        if d["segments"] == layout[1]
        and d["speed_mps"] == "1.5"
        and d["length_m"] == length
        and float(d["range_m"]) >= 10
    ]
    axes[2].plot(
        [float(d["range_m"]) for d in p],
        [float(d["width_cm"]) for d in p],
        "o-",
        color=color,
        lw=2,
    )
axes[2].set_ylabel("Along-track width (cm)")
axes[2].set_ylim(bottom=0)
for ax, title in zip(
    axes, ["Flat bottom", "Added competing echo", "Point response at −3 dB"]
):
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.set_xlabel("Slant range (m)")
    ax.set_xticks([10, 20, 25, 40])
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False
)
fig.text(
    0.05,
    0.02,
    "Simulated at 455 kHz and 1.5 m/s. Depth panels count rejected cells as misses. Coherence threshold 0.85.",
    color="#42556a",
)
fig.tight_layout(rect=(0, 0.065, 1, 0.89))
fig.savefig("results/comparison.png", dpi=150)
