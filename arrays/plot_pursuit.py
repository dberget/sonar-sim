"""Read saved trials and compare competing failure modes."""

import csv

import matplotlib.pyplot as plt
import numpy as np


def load(name):
    with open("results/" + name + ".csv") as f:
        return list(csv.DictReader(f))


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
fig.subplots_adjust(left=0.16, right=0.95, bottom=0.19, top=0.70, wspace=0.68)
ink = "#12304a"
fig.text(
    0.033,
    0.894,
    "40 m sonar tests    /    Where the signal is lost",
    fontsize=18,
    color=ink,
    weight="bold",
)
fig.text(
    0.033,
    0.816,
    "Design B   •   simulated recovery   •   each panel changes one test at a time",
    fontsize=11,
    color="#425469",
)
base = load("offaxis_control")
data = load("strip_12_1")
left = [
    float(next(x["nominal"] for x in base if x["case"] == k))
    for k in ["center", "offset", "double", "refocus"]
]
right = [
    float(
        next(
            x["accepted_pct"]
            for x in data
            if x["terrain"] == "rock" and x["code"] == k and float(x["targets"]) == 2
        )
    )
    for k in ["linear", "opposed", "relay", "pri"]
]
for ax, title, labels, values in zip(
    axes,
    ["18 cm offset, known range", "Rough rock, range search"],
    [
        [
            "Centered reference",
            "Offset, fixed beam",
            "Offset, 2× energy",
            "Offset, aimed RX",
        ],
        ["One TX", "Simultaneous", "Sequential, 0.5 ms", "Alternating, 55 ms"],
    ],
    [left, right],
):
    ax.set_title(title, loc="left", weight="bold", color=ink, fontsize=12, pad=13)
    ax.barh(
        range(4),
        values,
        color=["#7290a6", "#b44e2b", "#7290a6", "#087565"],
        height=0.63,
    )
    ax.axvline(90, ls="--", lw=1, color=ink, alpha=0.65)
    for i, x in enumerate(values):
        ax.text(
            x - 1.5,
            i,
            f"{x:.1f}%",
            va="center",
            ha="right",
            color="white",
            weight="bold",
            fontsize=10,
        )
    ax.set(
        xlim=(0, 100), yticks=range(4), yticklabels=labels, xticks=np.arange(0, 101, 20)
    )
    ax.invert_yaxis()
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.set_xlabel("Recovery (%)", labelpad=8)
fig.text(
    0.033,
    0.017,
    "Left   16 RX, bed + point, 1,024 cells.       Right   36 RX, two points above bed, 128 windows.       Dashed line   90% goal.",
    fontsize=9,
    color=ink,
)
fig.savefig("results/pursuit.png", dpi=160)
