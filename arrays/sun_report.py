"""Comparison on matched scenes and independent checks for the longer layout."""

import numpy as np

from elements468 import OUT, s
from sunflower468 import geometry


def load(design, mode="stress"):
    return np.genfromtxt(OUT / f"sun{design}_{mode}.csv", delimiter=",", names=True)


def summarize(design, mode="stress"):
    data = load(design, mode)
    print(design, mode)
    results = []
    for ts in [-45, -55]:
        group = data[(data["count"] == 2) & (data["ts_db"] == ts)]
        results.append(100 * group["hit"].mean())
        print(
            ts,
            len(group),
            int(group["hit"].sum()),
            round(results[-1], 2),
            int(
                np.sum(
                    (group["hit"] == 1)
                    & (abs(group["separation_m"] - group["actual_m"]) < 0.0254)
                )
            ),
        )
    ctrl = data[data["count"] < 2]
    print("false", int(ctrl["split"].sum()), len(ctrl))
    return results


def plot():
    plt = s.plt
    fig = plt.figure(figsize=(12.2, 6.5), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.8], height_ratios=[1, 1, 0.8])
    colors = ["#006e70", "#be5c24"]
    for i, (w, title) in enumerate(
        [(124, "Circular sunflower"), ("180x32", "Elongated sunflower")]
    ):
        ax = fig.add_subplot(gs[:2, 0] if i == 0 else gs[2, 0])
        arr = geometry(w) * 1000
        u = arr[:, 2] * np.sqrt(2)
        x = arr[:, 0]
        ax.scatter(u, x, s=6, color=colors[0])
        if i:
            np.savetxt(
                OUT / "sunflower180x32_mm.csv",
                np.column_stack([np.arange(468), u, x]),
                delimiter=",",
                fmt=["%d", "%.6f", "%.6f"],
                header="element,along_mm,across_mm",
                comments="",
            )
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("mm")
        ax.grid(alpha=0.12)
        if i:
            ax.set_xlabel("Along face (mm)")
    ax = fig.add_subplot(gs[:, 1])
    designs = ["X", 124, 24, 32, "160x24", "180x32"]
    results = np.array([summarize(w) for w in designs])
    for k in range(2):
        bars = ax.barh(
            np.arange(6) + 0.34 * k,
            results[:, k],
            height=0.29,
            color=colors[k],
            label=["−45 dB", "−55 dB"][k],
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=5)
    ax.axvline(90, color="#212c3a", ls="--", lw=1)
    ax.set_yticks(
        np.arange(6) + 0.17,
        [
            "X control",
            "124 mm circle",
            "124 × 24 mm",
            "124 × 32 mm",
            "160 × 24 mm",
            "180 × 32 mm",
        ],
    )
    ax.set_xlim(0, 112)
    ax.invert_yaxis()
    ax.set_xlabel("Correct pairs (%)   /   440 trials per bar")
    ax.set_title(
        "14-inch pair   /   unequal returns at 28.5–30.8 m", loc="left", pad=10
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.savefig(OUT / "sunflower468.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
    for tag in ["holdout", "final"]:
        summarize("180x32", tag)
