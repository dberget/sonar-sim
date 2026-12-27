"""Print paired measurements and make a single still from the saved ping data."""

import numpy as np

import elements468 as m
from live468 import FINE
from runlive468 import render


def summarize(suffix):
    d = np.genfromtxt(m.OUT / f"blind468{suffix}.csv", delimiter=",", skip_header=1)
    print(suffix)
    rates = []
    for key in np.unique(d[:, 1:4], axis=0):
        a = d[np.all(d[:, 1:4] == key, axis=1)]
        print(key[:2], len(a), a[:, -3:].sum(0))
        if key[0] == 2:
            rates.append(100 * a[:, -2].mean())
    s = np.genfromtxt(
        m.OUT / f"oneping468{suffix}.csv",
        delimiter=",",
        skip_header=1,
        dtype=None,
        encoding="utf8",
    )
    for full in [False, True]:
        x = np.array([list(row)[1:] for row in s if row[0] == full], float)
        print(
            full,
            "max clip, ghost, mean bed",
            x[:, 1].max(),
            x[:, 5].max(),
            x[:, 6].mean(),
        )
    return rates


def figure():
    plt = m.s.plt
    fig, axs = plt.subplots(
        2, 2, figsize=(12, 6.6), layout="constrained", width_ratios=(1, 1.35)
    )
    colors = ["#965324", "#007773"]
    keys = ["", "_forward"]
    ts = [-55, -45, -40, -35, -30]
    for i, label in enumerate(["Wide fan", "Forward-biased fan"]):
        suffix = keys[i]
        rates = summarize(suffix)
        data = np.load(m.OUT / f"oneping156{suffix}.npz")
        img = render(data["filtered"])
        ax = axs[i, 0]
        ax.imshow(
            20 * np.log10(img[:361, 125:501] + 1e-12),
            extent=(0, 30, 18, 0),
            aspect="auto",
            vmin=-67,
            vmax=-31,
            cmap=m.s.PALETTE,
        )
        ax.set(title=label + "   /   near field", ylabel="Depth (ft)")
        ax = axs[0, 1]
        y = data["detail"]
        ax.plot(
            FINE[: len(y)],
            10 * np.log10(y / y.max()),
            label=label,
            color=colors[i],
            lw=2,
        )
        axs[1, 1].plot(ts, rates, "o-", color=colors[i], lw=2, label=label)
    axs[1, 0].set_xlabel("Forward distance (ft)")
    ax = axs[0, 1]
    for x in (5.666, 6.334):
        ax.axvline(x, color="grey", ls=":")
    ax.set(
        xlim=(4.8, 7.2),
        ylim=(-31, 1),
        title="100 ft   /   center ping, two targets 14 inches apart",
        ylabel="MUSIC score (relative dB)",
        xlabel="Elevation below horizontal (degrees)",
    )
    axs[1, 1].set(
        xlabel="Assumed target strength per point (dB)",
        ylabel="Correct pairs (%)",
        title="440 trials per strength   /   10 RPM",
        ylim=(-3, 104),
        xticks=ts,
    )
    axs[1, 1].axhline(90, color="grey", ls="--")
    for ax in axs[:, 1]:
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.15)
    fig.savefig(m.OUT / "joint468.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    figure()
