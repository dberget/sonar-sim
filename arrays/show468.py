"""Render the eleven discrete, time-of-flight-corrected pings without interpolation."""

import subprocess

import numpy as np
from PIL import Image, ImageDraw

from elements468 import OUT, layout, render, s
from lvs34_video import font
from spin468 import CACHE, DT, RPM, STEPS

W, H = 1600, 900
WHITE = "#e3edf3"
MUTED = "#9eb4c1"
TEAL = "#5de0d8"
ORANGE = "#ffac5c"


def frame(n, sector=False):
    prefix = "sector" if sector else "ping"
    power = np.load(CACHE / f"{prefix}{n}.npy")
    amp = render(power)
    level = 20 * np.log10(np.maximum(amp, 1.0e-8))
    pic = Image.fromarray(
        (255 * s.PALETTE(np.clip((level + 67) / 36, 0, 1))[:, :, :3]).astype(np.uint8)
    )
    im = Image.new("RGB", (W, H), "#09141f")
    draw = ImageDraw.Draw(im)

    def text(x, y, label, size=18, col=WHITE, bold=False, anchor="la"):
        draw.text((x, y), label, font=font(size, bold), fill=col, anchor=anchor)

    text(50, 25, "Forward sonar", 32, bold=True)
    text(
        339,
        34,
        "468 ELEMENTS   /   SPLIT TRANSMIT SIMULATION"
        if sector
        else "468-ELEMENT SIMULATION",
        20,
        ORANGE,
        True,
    )
    text(
        1550,
        30,
        f"{RPM} RPM     /     ping {n + 6:02d} of 11     /     {(n + 5) * DT:.3f} s",
        22,
        anchor="ra",
    )

    def panel(left, top, width, height, x0, x1, z0, z1, xinc, zinc):
        box = (
            round((x0 + 10) * 2000 / 160),
            round(z0 * 20),
            round((x1 + 10) * 2000 / 160) + 1,
            round(z1 * 20) + 1,
        )
        im.paste(
            pic.crop(box).resize((width, height), Image.Resampling.LANCZOS), (left, top)
        )
        grid = ImageDraw.Draw(im, "RGBA")
        for x in range(max(0, x0), x1 + 1, xinc):
            cx = left + (x - x0) / (x1 - x0) * (width - 1)
            grid.line((cx, top, cx, top + height), fill=(190, 220, 240, 34))
            text(cx, top - 9, str(x), 17, MUTED, anchor="mb")
        for z in range(z0, z1 + 1, zinc):
            cy = top + (z - z0) / (z1 - z0) * (height - 1)
            grid.line((left, cy, left + width, cy), fill=(190, 220, 240, 34))
            text(left - 10, cy, str(z), 16, MUTED, anchor="rm")
        cx = left + (40 / s.FT - x0) / (x1 - x0) * (width - 1)
        for y in range(top, top + height - 5, 15):
            grid.line((cx, y, cx, y + 6), fill=(89, 230, 231, 140))
        text(cx, top + height + 6, "40 m", 16, TEAL, True, anchor="ma")

    panel(58, 111, 1480, 352, -10, 150, 0, 25, 10, 5)
    text(58, 506, "Long-range detail", 22, WHITE, True)
    text(996, 510, "Distance and depth in feet", 16, MUTED, anchor="ra")
    panel(58, 574, 932, 250, 100, 150, 8, 24, 5, 4)
    text(1040, 506, "Transmit heading", 22, WHITE, True)
    heading = n * 6 * RPM * DT
    text(1540, 508, f"{heading:+.0f}°", 22, TEAL, True, anchor="ra")
    center = np.array([1287, 728])

    def at(angle, rad):
        a = np.deg2rad(angle)
        return tuple(center + [rad * np.sin(a), -rad * np.cos(a)])

    draw.pieslice(
        (center[0] - 164, center[1] - 164, center[0] + 164, center[1] + 164),
        -90 + heading - 10,
        -90 + heading + 10,
        fill="#113c49",
    )
    for a in [-60, -30, 0, 30, 60]:
        draw.line([tuple(center), at(a, 164)], fill="#2a4758")
        text(*at(a, 188), f"{a}°", 15, MUTED, anchor="mm")
    draw.line([tuple(center), at(heading, 164)], fill=TEAL, width=3)
    draw.line(
        [tuple(center), at(heading + 6 * RPM * 80 / s.C, 164)], fill=ORANGE, width=2
    )
    text(1040, 757, "Transmit", 17, TEAL, True)
    text(1170, 757, "Receive at 40 m   (+3.24°)", 17, ORANGE, True)
    text(1040, 800, "3 × 156 elements   /   assumed ±8° tilt", 17)
    text(1040, 835, "10× slow motion   •   15 simulated pings/s", 16, MUTED)
    return im


def diagram():
    fig, ax = s.plt.subplots(figsize=(10, 3.35), layout="constrained")
    for a, color, label in zip(
        layout().reshape(3, 156, 3),
        ["#007677", "#465775", "#c66415"],
        ["+8°", "0°", "−8°"],
    ):
        ax.scatter(
            (a[:, 2] - a[:, 1]) * 1000 / np.sqrt(2),
            1000 * a[:, 0],
            s=6,
            color=color,
            label=label,
        )
    ax.set_aspect("equal")
    ax.set(
        xlim=(-82, 82),
        ylim=(-24, 24),
        xlabel="Along the face (mm)",
        ylabel="Across (mm)",
    )
    ax.set_title(
        "Assumed X layout    /    156 elements per line    /    face projection",
        loc="left",
    )
    ax.legend(ncol=3, loc="upper center", frameon=False)
    fig.savefig(OUT / "layout468.png", dpi=160)
    s.plt.close(fig)


def movie(sector=False):
    name = "split468" if sector else "spin468"
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            "3/2",
            "-i",
            "-",
            "-vf",
            "fps=30",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / f"{name}.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for n in STEPS:
            im = frame(n, sector)
            if n == 0:
                im.save(OUT / f"{name}.png")
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    diagram()
    movie()
