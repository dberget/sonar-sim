"""Compare the commanded frequency and compressed point echoes."""

import matplotlib.pyplot as plt

from waves import R, U, db, emit, model, patterns, profile

channel = model("B")
fig, axes = plt.subplots(3, 2, figsize=(10, 6.5))
fig.subplots_adjust(
    top=0.81, bottom=0.13, hspace=0.48, wspace=0.26, left=0.1, right=0.97
)
fig.text(
    0.1,
    0.93,
    "What a single target sounds like to the receiver",
    fontsize=18,
    weight="bold",
    color="#12273c",
)
fig.text(
    0.1,
    0.88,
    "Design B   /   stationary reflector at 40 m   /   8 mJ per transmitter   /   simulated matched filter",
    fontsize=10,
    color="#475569",
)
for row, (label, title, color) in enumerate(
    [
        ("linear", "Linear CHIRP", "#225898"),
        ("sine3", "Three sine cycles", "#bd4827"),
        ("dwell_0.5_1_1", "Response-shaped sweep", "#007362"),
    ]
):
    _, f, taper = next(x for x in patterns(channel) if x[0] == label)
    ref, _ = emit(f, taper, *channel)
    p = profile(ref, 0)
    a, b = axes[row]
    a.set_title(title, fontsize=11, loc="left", color=color, weight="bold")
    a.plot(U, 455 + 75 * f, color=color, lw=2)
    a.set(xlim=(0, 1), ylim=(375, 535), yticks=[380, 455, 530], ylabel="kHz")
    b.plot(100 * R, db(p / p.max()), color=color, lw=1)
    b.set(xlim=(-32, 32), ylim=(-55, 3), ylabel="dB", yticks=[-50, -25, 0])
    if row == 0:
        b.set_title("Echo level relative to peak", loc="left", fontsize=11)
    if row == 1:
        b.annotate(
            "Ghost at +25 cm",
            xy=(25, -4),
            xytext=(3, -10),
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            arrowprops={"arrowstyle": "->", "color": color},
            fontsize=9,
            color=color,
        )
    for ax in [a, b]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.tick_params(labelsize=9)
axes[-1, 0].set_xlabel("Time into ping (ms)")
axes[-1, 1].set_xlabel("Range error (cm)")
fig.savefig("results/waves.png", dpi=165)
