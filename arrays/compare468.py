"""Display-scale artifact measurements and comparison of two separate scans."""

import csv

import numpy as np

from elements468 import OUT, render, s
from show468 import movie
from spin468 import CACHE, STEPS
from sweep468 import X


def measure():
    with (OUT / "ghost468.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["ping", "mode", "ghost_db", "bottom_db", "fish_db", "distant_db"])
        for n in STEPS:
            for mode in ["ping", "sector", "taper", "bands"]:
                p = np.load(CACHE / f"{mode}{n}.npy")
                if mode == "taper":
                    p = p.mean(2)
                if mode == "bands":
                    for k in range(5):
                        out.writerow([n, s.FREQ[k] / 1000, *levels(render(p[:, :, k]))])
                else:
                    out.writerow([n, mode, *levels(render(p))])


def levels(a):
    return [
        20 * np.log10(v.max())
        for v in [
            a[:100, 240:360],
            a[200:350, 90:240],
            a[190:254, 480:550],
            a[200:340, 1710:1810],
        ]
    ]


def plot():
    plt = s.plt
    fig = plt.figure(figsize=(12, 6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.4])
    for i, (key, title) in enumerate(
        [("ping", "Broad transmit"), ("sector", "Two overlapping transmit sectors")]
    ):
        ax = fig.add_subplot(gs[i, 0])
        a = render(np.load(CACHE / f"{key}0.npy"))
        ax.imshow(
            20 * np.log10(a[:361, 125:501] + 1e-12),
            extent=(0, 30, 18, 0),
            vmin=-67,
            vmax=-31,
            cmap=s.PALETTE,
            aspect="auto",
        )
        ax.set(title=title, ylabel="Depth (ft)")
        if i:
            ax.set_xlabel("Forward distance (ft)")
    ax = fig.add_subplot(gs[:, 1])
    data = np.load(OUT / "pairs468.npz")
    for key, label, color in [
        ("Broad", "Broad, five bands", "#8d9ba9"),
        ("High two", "Focused, upper two bands", "#c27218"),
        ("High two + edge TX", "Focused, upper two, edges boosted", "#027d79"),
    ]:
        p = data["8" + key]
        ax.plot(
            X * 100 / 2.54, 10 * np.log10(p / p.max()), label=label, color=color, lw=2.4
        )
    for x in [-7, 7]:
        ax.axvline(x, color="#737983", ls=":")
    ax.axhline(-3, color="#737983", ls="--")
    ax.set(
        title="Separate focus test   /   14 inches apart at 100 ft",
        xlim=(-22, 22),
        ylim=(-14, 0.65),
        xlabel="Offset along elevation arc (inches)",
        ylabel="Power relative to each curve’s peak (dB)",
    )
    ax.grid(alpha=0.12)
    ax.legend(loc="lower center")
    fig.savefig(OUT / "compare468.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
    movie(True)
    measure()
