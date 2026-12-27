"""Wave drives and held-out separation at the calibrated operating points."""

import csv

import matplotlib.pyplot as plt

from simultaneous import U, signals

with open("results/sim_control.csv") as f:
    data = [
        r for r in csv.DictReader(f) if r["design"] == "B" and float(r["range"]) == 40
    ]
fig, axes = plt.subplots(4, 2, figsize=(10, 6), width_ratios=[1, 1.25])
fig.subplots_adjust(
    top=0.78, left=0.10, right=0.92, bottom=0.12, hspace=0.36, wspace=0.23
)
blue, orange, ink = "#19689b", "#c15120", "#173348"
fig.text(
    0.10,
    0.92,
    "One ping, four ways to spend 8 mJ",
    fontsize=18,
    color=ink,
    weight="bold",
)
fig.text(
    0.10,
    0.865,
    "Design B   /   40 m   /   1 m vertical gap   /   1,024 simulated cells per condition",
    fontsize=11,
    color=ink,
)
fig.text(0.10, 0.813, "Transmitter 1", color=blue, weight="bold")
fig.text(0.245, 0.813, "Transmitter 2", color=orange, weight="bold")
fig.text(0.53, 0.813, "Both depths correct", color=ink, weight="bold")
for i, (code, title) in enumerate(
    [
        ("linear", "Single"),
        ("opposed", "Opposite sweeps"),
        ("overlap", "Partial overlap"),
        ("relay", "Sequential"),
    ]
):
    a, b = axes[i]
    row = next(
        r
        for r in data
        if r["rig"].startswith(code + "/")
        and (code != "linear" or r["rig"].startswith("linear/0/"))
    )
    for j, (f, _) in enumerate(signals(code)):
        mask = abs(f) <= 1
        a.plot(U[mask], 455 + 75 * f[mask], color=[blue, orange][j], lw=2.4)
    a.set(xlim=(0, 1), ylim=(370, 540), yticks=[380, 455, 530])
    a.text(
        0.02,
        0.78 if i == 0 else 0.1,
        title,
        transform=a.transAxes,
        fontsize=9,
        weight="bold",
        color=ink,
        bbox={"color": "white", "pad": 0.8, "alpha": 0.9},
    )
    b.set(xlim=(0, 110), ylim=(-0.55, 1.55), yticks=[], xticks=[0, 25, 50, 75, 100])
    for j, (key, label) in enumerate([("weak", "Weak"), ("nominal", "Nominal")]):
        x = float(row[key])
        b.barh(j, x, 0.76, color=["#58778b", "#007365"][j])
        b.text(1, j, label, va="center", color="white", fontsize=10)
        b.text(x + 1, j, f"{x:.1f}%", va="center", fontsize=10, color=ink)
    for ax in [a, b]:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.14)
        ax.tick_params(labelsize=9, labelbottom=i == 3)
        ax.set_axisbelow(True)
axes[-1, 0].set_xlabel("Time (ms)     •     Frequency (kHz) on vertical axis")
axes[-1, 1].set_xlabel("Separation rate (%)")
fig.savefig("results/simultaneous.png", dpi=160)
