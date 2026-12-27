"""Plot recovery and false rates from held-out same-range windows."""

import csv

import matplotlib.pyplot as plt
import numpy as np

labels = [
    "Single flash",
    "Fixed cancellation",
    "Equal power, fixed",
    "Shift ±4 cm",
    "Shift ±8 cm",
    "Shift ±12 cm",
    "Reverse ±4 cm",
]
modes = ["one", "null", "equal", "swing", "swing2", "swing3", "swing-1"]
fig, (a, b) = plt.subplots(
    1, 2, figsize=(10.6, 5.6), width_ratios=[2.6, 1], sharey=True
)
fig.subplots_adjust(left=0.21, right=0.95, top=0.72, bottom=0.13, wspace=0.18)
ink = "#15334a"
fig.text(
    0.045,
    0.91,
    "Finding a fish beside a bright rock",
    size=18,
    weight="bold",
    color=ink,
)
fig.text(
    0.045,
    0.846,
    "40 m   /   two rock reflections   /   moving fish   /   8 mJ total energy   /   256 held-out windows per condition",
    size=10,
    color=ink,
)
for name, dy, color in [("A", -0.18, "#26629a"), ("B", 0.18, "#00776a")]:
    with open(f"results/flash_{name}_angles.csv") as f:
        rows = {x["mode"]: x for x in csv.DictReader(f)}
    for ax, key, xmax in [
        (a, "accepted", 108),
        (b, "false", max(16, 1.3 * max(float(r["false"]) for r in rows.values()))),
    ]:
        vals = [float(rows[m][key]) for m in modes]
        y = np.arange(len(labels)) + dy
        ax.barh(y, vals, 0.32, color=color, label="Design " + name)
        for x, i in zip(vals, y):
            ax.text(x + xmax * 0.014, i, f"{x:.1f}", color=ink, fontsize=9, va="center")
        ax.set_xlim(0, xmax)
for ax, title in [
    (a, "Fish correctly detected and located (%)"),
    (b, "False alarms (%)"),
]:
    ax.set_title(title, loc="left", fontsize=11, color=ink, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9)
a.set_yticks(np.arange(len(labels)), labels)
a.invert_yaxis()
a.axvline(90, color=ink, ls=":", alpha=0.6)
b.axvline(5, color=ink, ls=":", alpha=0.6)
fig.legend(
    *a.get_legend_handles_labels(),
    frameon=False,
    ncol=2,
    bbox_to_anchor=(0.935, 0.842),
    fontsize=9,
)
fig.text(
    0.045,
    0.032,
    "Shifts move the quiet direction of the transmit pair across the rock. Dotted lines show 90% recovery and 5% false alarms.",
    size=9,
    color=ink,
)
fig.savefig("results/flash.png", dpi=160)
