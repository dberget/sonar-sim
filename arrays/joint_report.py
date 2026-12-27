"""Summarize randomized trials without pooling repeated lake backgrounds."""

import numpy as np

from elements468 import OUT, s


def load(mode):
    return np.genfromtxt(
        OUT / f"coherent_{mode}_forward.csv", delimiter=",", names=True
    )


def hits(data, ts):
    return data[(data["count"] == 2) & (data["ts_db"] == ts)]


def figure():
    plt = s.plt
    modes = ["center", "fresh", "stress"]
    names = ["Center strip", "All three strips", "Three strips, harder scene"]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.5, 4.8), layout="constrained", width_ratios=(1.27, 1)
    )
    colors = ["#007873", "#b45c22"]
    for j, ts in enumerate([-45, -55]):
        rates = [100 * hits(load(m), ts)["hit"].mean() for m in modes]
        bars = a.barh(
            np.arange(3) + 0.34 * j,
            rates,
            height=0.30,
            label=f"−{-ts} dB",
            color=colors[j],
        )
        a.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10)
    a.set(
        yticks=np.arange(3) + 0.17,
        yticklabels=names,
        xlim=(0, 115),
        xlabel="Correct pairs (%)",
    )
    a.invert_yaxis()
    a.axvline(90, color="#303e47", ls="--", lw=1.25)
    a.set_title("14 inches apart at 100 ft¹", loc="left", weight="bold")
    a.legend(ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.15))
    a.set_xticks([0, 25, 50, 75, 90, 100])
    data = hits(load("spacing"), -55)
    b.scatter(
        data["actual_m"] / 0.0254,
        data["separation_m"] / 0.0254,
        c=colors[1],
        alpha=0.38,
        s=10,
        edgecolors="none",
    )
    b.plot([8, 24], [8, 24], lw=1.3, color="#26364c", ls="--")
    b.set(
        xlim=(7, 25),
        ylim=(6, 27),
        xlabel="Actual spacing (in)",
        ylabel="Estimated spacing (in)",
    )
    b.set_title("Random spacing at −55 dB", loc="left", weight="bold")
    for ax in [a, b]:
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    b.text(
        0,
        -0.21,
        "Only returned estimates are plotted. Misses count in rates.",
        transform=b.transAxes,
        fontsize=9,
    )
    fig.supxlabel(
        "¹ Harder scene varies range from 28.5 to 30.8 m, bearing and echo strength. Each bar includes 440 trials.",
        fontsize=10,
    )
    fig.savefig(OUT / "coherent468.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()
    for mode in ["baseline", "center", "fresh", "stress", "spacing"]:
        data = load(mode)
        for ts in [-45, -55]:
            a = hits(data, ts)
            print(
                mode,
                ts,
                "acquired, correct, within one inch, median absolute error in inches",
                int(a["acquired"].sum()),
                int(a["hit"].sum()),
                int(
                    (
                        (abs(a["separation_m"] - a["actual_m"]) < 0.0254)
                        & (a["hit"] == 1)
                    ).sum()
                ),
                round(np.nanmedian(abs(a["separation_m"] - a["actual_m"])) / 0.0254, 2),
            )
    timings = load("speed")
    print(
        "median, p95, max",
        np.percentile(timings["ms"], [50, 95, 100]),
        "streak peak",
        timings["streak_db"].max(),
    )
