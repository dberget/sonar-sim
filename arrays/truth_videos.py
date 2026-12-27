"""Explain the three existing replays with synchronized simulator coordinates."""

import csv
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from hybrid_motion import LAYOUTS, OUT, SCENES, targets
from hybrid_videos import AQUA, INK, MUTE, ROOT, font, names, palette
from random_lakes import KINDS, sector
from truth_context import FT

W, H = 1920, 1080
PINK = "#f6a5ee"
Y = 516
PW, PH = 420, 424
X0, X1, Z0, Z1 = 90, 102, 3, 17
xx = np.linspace(X0, X1, PW) * FT
zz = np.linspace(Z0, Z1, PH)[:, None] * FT
coords = np.array(
    [(np.rad2deg(np.arctan2(zz, xx)) - 2) / 0.05, (np.hypot(xx, zz) - 28) / 0.025]
)


def project(r, e):
    return r * np.cos(np.deg2rad(e)) / FT, r * np.sin(np.deg2rad(e)) / FT


def loc(x, z):
    return (x - X0) * (PW - 1) / (X1 - X0), (z - Z0) * (PH - 1) / (Z1 - Z0)


@lru_cache
def reference(scene):
    bg = Image.new("RGB", (PW, PH), "#0b2030")
    d = ImageDraw.Draw(bg)
    for z in range(4, 17, 2):
        v = loc(90, z)[1]
        d.line((0, v, PW, v), fill="#173346")
    for x in [92, 94, 96, 98, 100]:
        u = loc(x, 3)[0]
        d.line((u, 0, u, PH), fill="#173346")
    k = scene if scene != "hold" else "rocks"
    chunks, _ = sector(k, 136000 + 100 * KINDS.index(k))
    for xyz, _, _ in chunks:
        x, z = loc(np.hypot(xyz[:, 0], xyz[:, 1]) / FT, xyz[:, 2] / FT)
        d.point(list(zip(x, z)), fill="#758499")
    return bg


def draw(images, wide, scene, n, compare, large=False):
    spin = scene != "hold"
    time = (n - 4 if spin else n) / 15
    heading = 60 * time if spin else 0
    pts = targets(time, heading)
    if large:
        from fish_scene import fish

        bodies = fish(time, heading)
    fig = Image.new("RGB", (W, H), "#091422")
    d = ImageDraw.Draw(fig)

    def text(x, y, s, size=22, color=INK, b=False, anchor="la"):
        d.text((x, y), s, fill=color, font=font(size, b), anchor=anchor)

    kind = {
        "open": "Open water",
        "rocks": "Boulders",
        "hold": "Boulders",
        "weeds": "Weeds",
        "surface": "Surface chop",
        "timber": "Timber",
    }[scene]
    text(65, 18, "Forward sonar   /   " + kind, 32, INK, True)
    text(
        1855,
        23,
        (
            f"10 RPM    /    {heading:+.0f}° heading    /    5× slower"
            if spin
            else f"Fixed head    /    {time:.2f} s    /    Real time"
        ),
        23,
        AQUA,
        True,
        "ra",
    )
    text(
        65,
        62,
        "Simulated wide view   •   Variable-pitch X   •   Distance and depth in feet",
        20,
        MUTE,
    )
    text(
        1855,
        62,
        "Three fish in the box   /   A and C are pike, B is a walleye"
        if large
        else "All three targets are inside the box. No fish outside it.",
        20,
        AQUA,
        False,
        "ra",
    )
    left, top, width, height = 65, 119, 1790, 277

    def wide_xy(x, z):
        return left + width * (x + 10) / 160, top + height * z / 25

    level = np.clip((wide.astype(float) / 2 - 125 + 88) / 47, 0, 1)
    pic = Image.fromarray(palette[np.uint8(level * 255)]).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    fig.paste(pic, (left, top))
    grid = ImageDraw.Draw(fig, "RGBA")
    for x in range(0, 151, 10):
        u = wide_xy(x, 0)[0]
        grid.line((u, top, u, top + height), fill=(170, 189, 200, 34))
        text(u, top - 8, str(x), 18, MUTE, False, "ms")
    for z in range(0, 26, 5):
        v = wide_xy(0, z)[1]
        grid.line((left, v, left + width, v), fill=(170, 189, 200, 34))
        text(left - 12, v, str(z), 18, MUTE, False, "rm")
    d.rectangle([wide_xy(X0, Z0), wide_xy(X1, Z1)], outline=AQUA, width=3)
    for h, (r, e, *_) in enumerate(pts):
        u, v = wide_xy(*project(r, e))
        col = AQUA if h < 2 else PINK
        for side in (-1, 1):
            d.line((u + side * 5, v, u + side * 11, v), fill=col, width=2)
    labels = [
        "Ground truth",
        *(names if compare else ["Adaptive beams", "Resolved view", "Centered view"]),
    ]
    sub = [
        "Fish profiles   /   Gray = clutter"
        if large
        else "Dots = targets   /   Gray = clutter",
        *(
            [
                "468 receivers   /   centered",
                "468 receivers   /   centered",
                "256 receivers   /   centered",
            ]
            if compare
            else [
                "Before reconstruction",
                "Fits two nearby echoes",
                "Groups echoes within 45 cm",
            ]
        ),
    ]
    for j in range(4):
        x = 64 + 464 * j
        text(x, 425, labels[j], 27, AQUA if j == 0 else INK, True)
        text(x, 462, sub[j], 19, MUTE)
        if j == 0:
            pic = reference(scene)
        else:
            q = map_coordinates(images[j - 1], coords, order=1)
            levels = np.clip(
                (10 * np.log10(np.maximum(q, 1e-15) / (1.0 if large else 0.021)) + 31)
                / 31,
                0,
                1,
            )
            pic = Image.fromarray(palette[np.uint8(levels * 255)])
        fig.paste(pic, (x, Y))
        d.rectangle((x, Y, x + PW, Y + PH), outline="#355164")
        for z in [4, 8, 12, 16]:
            v = Y + loc(X0, z)[1]
            text(x - 8, v, str(z), 17, MUTE, False, "rm")
        for f in [90, 94, 98, 102]:
            text(x + loc(f, Z0)[0], Y - 7, str(f), 17, MUTE, False, "ms")
        for h, (r, e, az, phase, ts) in enumerate(pts):
            u, v = loc(*project(r, e))
            u += x
            v += Y
            col = AQUA if h < 2 else PINK
            if j == 0 and large:
                xyz = bodies[h][0]
                px, pz = loc(np.hypot(xyz[:, 0], xyz[:, 1]) / FT, xyz[:, 2] / FT)
                d.point(list(zip(x + px, Y + pz)), fill=col)
                side = -1 if h < 2 else 1
                text(
                    u + side * 39,
                    v,
                    "ABC"[h],
                    21,
                    col,
                    True,
                    "rm" if side < 0 else "lm",
                )
            elif j == 0:
                d.ellipse(
                    (u - 8, v - 8, u + 8, v + 8), fill=col, outline="white", width=1
                )
                side = -1 if h < 2 else 1
                text(
                    u + side * 18,
                    v,
                    "ABC"[h],
                    21,
                    col,
                    True,
                    "rm" if side < 0 else "lm",
                )
            else:
                for sign in [-1, 1]:
                    line = (u + sign * 15, v, u + sign * 25, v)
                    d.line(line, fill="#071221", width=6)
                    d.line(line, fill=col, width=3)
    text(
        65,
        963,
        "A   105 cm pike      B   72 cm walleye"
        if large
        else "A + B    Two targets, 14 in apart vertically",
        24,
        AQUA,
        True,
    )
    text(
        661,
        963,
        "C   115 cm pike" if large else "C    One separate target",
        24,
        PINK,
        True,
    )
    text(
        1855,
        963,
        "Ticks mark fish centers. Bright returns can come from other parts of the fish."
        if large
        else "Colored ticks mark true positions, even when no echo appears.",
        21,
        INK,
        False,
        "ra",
    )
    msg = (
        "The head turns past the targets. Echoes can fade as they move off-axis."
        if spin
        else "One bright mark between A and B can represent both targets. Other bright areas may be clutter."
    )
    text(65, 1010, msg, 21, MUTE)
    text(1855, 1010, "Brighter amber = stronger return", 21, "#ffca84", False, "ra")
    return fig


def movie(name, scenes, compare, large=False):
    folder = OUT / "fish" if large else OUT
    dest = ROOT / "fish" if large else ROOT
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
        "16",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / f"{name}_truth.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for scene in scenes:
            seq = [
                np.load(folder / f"{key}_{scene}.npy")
                for key in (LAYOUTS if compare else ["chirp"])
            ]
            wide = np.load(folder / f"wide_{scene}.npy", mmap_mode="r")
            assert all(len(v) == len(wide) for v in seq)
            for n in range(len(wide)):
                images = [x[n, 2] for x in seq] if compare else seq[0][n]
                fig = draw(images, wide[n], scene, n, compare, large)
                if n == 4 and scene == scenes[0]:
                    fig.save(dest / f"{name}_truth.png")
                ff.stdin.write(fig.tobytes() * (1 if scene == "hold" else 5))
    if ff.returncode:
        raise RuntimeError(ff.returncode)


if __name__ == "__main__":
    movie("centered", ["hold"], False)
    movie("layouts", ["hold"], True)
    movie("sweep", SCENES, True)
    with (ROOT / "truth.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "video",
                "scene",
                "frame_start_0",
                "frame_end_0",
                "time_s",
                "heading_deg",
                "id",
                "range_m",
                "elevation_deg",
                "azimuth_deg",
                "horizontal_ft",
                "depth_ft",
                "target_db",
            ]
        )
        for scene in ["hold", *SCENES]:
            for n in range(120 if scene == "hold" else 9):
                spin = scene != "hold"
                start = (9 * SCENES.index(scene) + n) * 5 if spin else n
                dt = (n - 4 if spin else n) / 15
                angle = dt * 60 if spin else 0
                for ident, (r, e, a, phase, ts) in zip("ABC", targets(dt, angle)):
                    w.writerow(
                        [
                            "sweep" if spin else "centered and layouts",
                            scene,
                            start,
                            start + 4 * spin,
                            start / 15,
                            angle,
                            ident,
                            r,
                            e,
                            a,
                            *project(r, e),
                            ts,
                        ]
                    )
