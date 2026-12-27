"""Render measured ping frames without temporal interpolation."""

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hybrid_motion import LAYOUTS, OUT, SCENES

ROOT = OUT.parent
INK = "#edf4f8"
MUTE = "#94a9bc"
AQUA = "#65e6ce"
W, H = 1600, 900
names = ["Original X", "Variable-pitch X", "Sunflower"]
details = [
    "468 RX    /    146 mm    /    ±8°",
    "468 RX    /    180 mm    /    ±6°",
    "256 RX    /    180 × 32 mm",
]
colors = np.array(
    [
        [3, 8, 17],
        [6, 14, 27],
        [27, 28, 44],
        [76, 38, 43],
        [155, 60, 28],
        [230, 112, 29],
        [255, 188, 72],
        [255, 248, 193],
    ]
)
palette = np.stack(
    [
        np.interp(np.linspace(0, len(c) - 1, 256), np.arange(len(c)), c)
        for c in colors.T
    ],
    1,
).astype("uint8")


@lru_cache
def font(size, bold):
    return ImageFont.truetype(
        str(
            Path("/System/Library/Fonts/Supplemental")
            / ("Arial Bold.ttf" if bold else "Arial.ttf")
        ),
        size,
    )


def frame(images, scene, n, compare):
    spin = scene != "hold"
    fig = Image.new("RGB", (W, H), "#091422")
    d = ImageDraw.Draw(fig)

    def label(x, y, s, size=22, color=INK, bold=False, anchor="la"):
        d.text((x, y), s, fill=color, font=font(size, bold), anchor=anchor)

    label(57, 24, "FORWARD SONAR     /     SIMULATED PINGS", 19, AQUA, True)
    title = (
        "Rotating head   /   "
        + {
            "open": "Open water",
            "rocks": "Boulders",
            "weeds": "Weeds",
            "surface": "Surface chop",
            "timber": "Submerged timber",
        }.get(scene, "")
        if spin
        else (
            "Fixed head   /   Boulders"
            if compare
            else "Variable-pitch X   /   Boulders"
        )
    )
    label(55, 54, title, 36, INK, True)
    label(
        1544,
        28,
        "10 RPM    •    5× SLOWER" if spin else "FIXED HEAD    •    REAL TIME",
        20,
        AQUA,
        True,
        "ra",
    )
    label(
        1544,
        60,
        f"Heading  {(n - 4) * 4:+d}°     /     Ping  {n + 1} of 9"
        if spin
        else f"{n / 15:.2f} s      /      15 pings per second",
        22,
        INK,
        False,
        "ra",
    )
    d.rectangle((55, 115, 1545, 118), fill="#253547")
    d.rectangle((55, 115, 55 + 1490 * (n + 1) / (9 if spin else 120), 118), fill=AQUA)
    titles = names if compare else ["Adaptive beams", "Resolved view", "Centered view"]
    subs = (
        details
        if compare
        else [
            "Measured beam power",
            "Two-component reconstruction",
            "Group returns within 45 cm",
        ]
    )
    for col, image in enumerate(images):
        x = 61 + col * 506
        y = 204
        label(x, 133, titles[col], 26, INK, True)
        label(x, 166, subs[col], 18, MUTE)
        level = np.clip(
            (10 * np.log10(np.maximum(image, 1e-15) / 0.021) + 31) / 31, 0, 1
        )
        pic = Image.fromarray(palette[np.uint8(level * 255)]).resize(
            (462, 558), Image.Resampling.BILINEAR
        )
        fig.paste(pic, (x, y))
        d.rectangle((x, y, x + 462, y + 558), outline="#2e4557")
        for deg in [3, 5, 7, 9]:
            yy = y + 558 * (deg - 1.975) / 7.55
            d.line((x - 6, yy, x, yy), fill=MUTE, width=2)
            label(x - 9, yy, f"{deg}°", 15, MUTE, False, "rm")
        for r in range(4):
            xx = x + 154 * r
            label(xx, 771, f"{28 + r} m", 17, MUTE, False, "ma")
    label(
        58,
        820,
        "Centered view   •   Nearby echoes can merge"
        if compare
        else "Two targets 35.6 cm apart   +   one isolated return",
        22,
        AQUA,
        True,
    )
    label(
        58,
        852,
        "Slant range across   /   Elevation down   /   1.04 MHz   /   300 W peak",
        18,
        MUTE,
    )
    label(1540, 823, "31 dB display span     /     Fixed gain", 18, MUTE, False, "ra")
    ramp = Image.fromarray(palette[None, :, :]).resize((310, 10))
    fig.paste(ramp, (1230, 858))
    return fig


def movie(name, scenes, compare):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "15",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(ROOT / f"{name}.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for scene in scenes:
            seq = [
                np.load(OUT / f"{key}_{scene}.npy")
                for key in (LAYOUTS if compare else ["chirp"])
            ]
            for n in range(len(seq[0])):
                images = [x[n, 2] for x in seq] if compare else seq[0][n]
                fig = frame(images, scene, n, compare)
                if n == 4 and scene == scenes[0]:
                    fig.save(ROOT / f"{name}.png")
                ff.stdin.write(fig.tobytes() * (1 if scene == "hold" else 5))
    if ff.returncode:
        raise RuntimeError(ff.returncode)


if __name__ == "__main__":
    movie("centered", ["hold"], False)
    movie("sweep", SCENES, True)
    movie("layouts", ["hold"], True)
