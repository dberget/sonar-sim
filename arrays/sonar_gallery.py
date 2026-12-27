"""Plot measured power and reconstructed power from the same receiver replay."""

import matplotlib

from lake_sweep import IMAGE_OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from sonar_images import EL, KINDS, display_peak, load, p, render, rs, score

cmap = LinearSegmentedColormap.from_list(
    "echo",
    ["#040b18", "#0b1c35", "#273659", "#73405d", "#d56135", "#ffb644", "#fff9d5"],
)


def page(examples, compare=False):
    fg = "#e8f1f9"
    muted = "#acbecf"
    fig, axes = plt.subplots(
        len(examples),
        3,
        squeeze=False,
        figsize=(12, 1.4 + 3.42 * len(examples)),
        facecolor="#0a1323",
    )
    fig.subplots_adjust(
        top=1 - 0.86 / fig.get_figheight(),
        bottom=0.73 / fig.get_figheight(),
        left=0.066,
        right=0.966,
        wspace=0.12,
        hspace=0.37,
    )
    for row, (kind, number, n) in enumerate(examples):
        seed = 96000 + 100 * KINDS.index(kind) + number
        data = load(kind, seed)
        images = render(data, n)
        _j, count, ts, r, _az, e = data[0]["cases"][n]
        outcome = score(images["gated_AB"], r, e)
        label = (
            ("Separated" if outcome[0] else "Missed")
            if count == 2
            else ("False pair" if outcome[1] else "No pair")
        )
        print(kind, seed, n, label, r, e)
        modes = ["overview", "adaptive", "gated_AB"]
        titles = ["Original overview", "Adaptive beams", "Fused reconstruction"]
        if compare:
            from compare_original import sunflower

            assert number == 0 and n < 5
            images["legacy"] = np.load(IMAGE_OUT / f"five_{kind}.npy")[n]
            images["sun"] = render(sunflower(kind, seed), n)["gated_AA"]
            modes = ["legacy", "gated_AA", "sun"]
            titles = [
                "X · five-band overview",
                "X · reconstructed",
                "Sunflower · reconstructed",
            ]
        for col, (mode, title) in enumerate(zip(modes, titles)):
            ax = axes[row, col]
            im = images[mode]
            peak = display_peak(im)
            db = 10 * np.log10(np.maximum(im / peak, 1e-9))
            mesh = ax.imshow(
                db,
                extent=(rs[0] - 0.0125, rs[-1] + 0.0125, EL[-1] + 0.025, EL[0] - 0.025),
                cmap=cmap,
                vmin=-28,
                vmax=0,
                aspect="auto",
                interpolation="nearest",
            )
            ax.tick_params(colors=muted, labelsize=8, length=2)
            ax.set_xticks([28, 29, 30, 31])
            ax.set_yticks([3, 5, 7, 9])
            if col == 0:
                ax.set_ylabel("Elevation down (°)", color=muted, fontsize=9)
            else:
                ax.tick_params(labelleft=False)
            for spine in ax.spines.values():
                spine.set_color("#455369")
            if row == 0:
                ax.set_title(title, fontsize=13, weight="bold", color=fg, pad=32)
            tag = [
                kind.title()
                + "   /   "
                + ["Background", "Single target", "Two targets"][int(count)],
                f"{r:.2f} m    ·    {int(ts)} dB" if count else "No injected targets",
                label,
            ][col]
            if compare and col:
                found, num = score(im, r, e)
                tag = (
                    ("Separated" if found else "Missed")
                    if count == 2
                    else ("False pair" if num else "No pair")
                )
                if col == 1 and count:
                    tag += f"   /   {r:.2f} m   ·   {int(ts)} dB"
            ax.text(
                0,
                1.035,
                tag,
                transform=ax.transAxes,
                fontsize=10,
                color=fg if col != 2 else "#75dece",
                weight="bold",
            )
            if count:
                ax.plot(
                    r,
                    EL[0] - 0.025,
                    marker="v",
                    color="#67e9db",
                    clip_on=False,
                    markersize=5,
                )
                angles = (
                    e + np.rad2deg(p.D / (2 * r)) * np.array([-1, 1])
                    if count == 2
                    else [e]
                )
                for a in angles:
                    ax.plot(
                        rs[0] - 0.0125,
                        a,
                        marker=">",
                        color="#67e9db",
                        clip_on=False,
                        markersize=4,
                    )
            ax.set_xlim(28, 31)
            ax.set_ylim(9.5, 2)
    fig.text(
        0.066,
        0.19 / fig.get_figheight(),
        "Range (m)    /    Teal ticks mark injected positions    /    Relative power per panel",
        color=muted,
        fontsize=9,
    )
    cb = fig.colorbar(
        mesh,
        cax=fig.add_axes(
            [0.71, 0.32 / fig.get_figheight(), 0.255, 0.09 / fig.get_figheight()]
        ),
        orientation="horizontal",
        ticks=[-28, -20, -12, -6, 0],
    )
    cb.ax.tick_params(labelcolor=fg, labelsize=8, length=0)
    cb.outline.set_visible(False)
    fig.text(0.972, 0.26 / fig.get_figheight(), "dB", fontsize=8, color=fg)
    return fig


if __name__ == "__main__":
    with PdfPages(IMAGE_OUT / "lake_gallery.pdf") as pdf:
        scenes = [(k, 0, 4) for k in KINDS] + [("timber", 0, 0), ("bait", 0, 2)]
        for i in range(0, len(scenes), 3):
            fig = page(scenes[i : i + 3])
            pdf.savefig(fig)
            plt.close(fig)
    fig = page([("open", 0, 4), ("rocks", 0, 4), ("timber", 0, 4)])
    fig.savefig(IMAGE_OUT / "sonar_comparison.png", dpi=145)
