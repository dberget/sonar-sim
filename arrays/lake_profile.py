"""Plot one first-draw example of the angular resolution test."""

import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lake_picture import (
    EL,
    A,
    arr,
    bottom,
    captures,
    fit,
    idx,
    overview_bank,
    p,
    rs,
    surface,
)


def example():
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        *_, r, _az, el, x, _depth = list(captures(lib, "open", 70000, 1))[-1]
    k = abs(rs - r).argmin()
    b = next(b for i, j, b in overview_bank(arr) if i <= idx[k] < j)
    overview = abs(b @ x[:, k]) ** 2
    overview *= np.minimum(500 * overview / (abs(x[:, k]) ** 2).mean(), 1)
    c, broad = bottom(x)
    f = fit(c, surface(x, c), broad)
    adaptive = (
        (abs(f.d @ (f.w @ (f.phase[:, k] * x[:, k]))) ** 2).reshape(-1, len(EL)).max(0)
    )
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for angle, power, color, label in [
        (A[: len(overview)], overview, "#64748b", "Current overview"),
        (EL, adaptive, "#007a75", "Adaptive beams"),
    ]:
        y = np.deg2rad(angle - el) * r * 100
        db = 10 * np.log10(np.maximum(power, 1e-30))
        ax.plot(y, db - db[abs(y) < 80].max(), color=color, lw=2, label=label)
    for sign in [-1, 1]:
        ax.axvline(
            sign * p.D * 50,
            color="#ca5310",
            ls="--",
            label="True targets" if sign < 0 else None,
        )
    ax.set(
        xlim=(-80, 80),
        ylim=(-26, 2),
        xlabel="Vertical offset from pair midpoint (cm)",
        ylabel="Relative power (dB)",
    )
    ax.set_title(f"Open water  •  {r:.1f} m  •  −55 dB pair", loc="left", weight="bold")
    ax.legend(ncol=3, loc="lower center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(p.m.OUT / "lake_profile.png", dpi=145)


if __name__ == "__main__":
    example()
