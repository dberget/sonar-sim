"""Full forward view and a synchronized zoom, using only the original five bands."""

import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from fish_scene import fish
from hybrid_motion import targets
from livescope_fish import CACHE, OUT, m
from lvs34_video import font

ft = 0.3048
aqua = "#69e9d8"
pink = "#ffa3eb"
ink = "#edf5fb"
muted = "#b2c8d7"
lut = np.uint8(255 * m.s.PALETTE(np.linspace(0, 1, 256))[:, :3])


@lru_cache
def grid(width, height, x0, x1, z0, z1):
    x = np.linspace(x0, x1, width) * ft
    z = np.linspace(z0, z1, height)[:, None] * ft
    r = np.hypot(x, z)
    return np.array([np.rad2deg(np.arctan2(z, x)) / 0.15, (r - 0.25) / 0.025]), (
        r / 10
    ) ** 2.3 * 10 ** (0.04 * r / 10)


def scan(power, w, h, x0, x1, z0, z1):
    coord, factor = grid(w, h, x0, x1, z0, z1)
    db = 10 * np.log10(map_coordinates(power, coord, order=1) * factor + 1e-18)
    return Image.fromarray(lut[np.uint8(np.clip((db + 72) * 255 / 39, 0, 255))])


def frame(power, n, marked):
    img = Image.new("RGB", (1600, 1080 if marked else 720), "#09131d")
    d = ImageDraw.Draw(img)

    def text(x, y, s, size=18, color=ink, bold=False, anchor="la"):
        d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    text(61, 22, "FORWARD   /   LVS34 MODEL", 26, ink, True)
    text(515, 29, "SIMULATED SONAR", 17, "#ffae57", True)
    text(
        1560,
        26,
        "150 ft range    •    25 ft depth    •    Fixed head",
        20,
        muted,
        False,
        "ra",
    )
    h = 390 if marked else 540
    left = 64
    top = 106
    w = 1496
    img.paste(scan(power, w, h, -10, 150, 0, 25), (left, top))

    def xy(x, z):
        return left + (x + 10) * (w - 1) / 160, top + z * (h - 1) / 25

    g = ImageDraw.Draw(img, "RGBA")
    for r in range(0, 151, 10):
        x = xy(r, 0)[0]
        g.line((x, top, x, top + h), fill=(195, 215, 233, 27))
        text(x, top - 12, str(r), 18, ink, False, "mb")
    for z in range(0, 26, 5):
        y = xy(0, z)[1]
        g.line((left, y, left + w, y), fill=(195, 215, 233, 27))
        text(left - 12, y, str(z), 18, muted, False, "rm")
    text(
        left,
        img.height - 46,
        "3 × 156 elements     /     146 mm strips     /     530–1,100 kHz     /     15 pings per second",
        18,
        muted,
    )
    text(1560, img.height - 46, f"{n / 15:.2f} s", 19, ink, True, "ra")
    if not marked:
        return img
    d.rectangle([xy(90, 3), xy(102, 17)], outline=aqua, width=2)
    text(64, 524, "Sonar detail", 23, ink, True)
    text(842, 524, "Simulated fish positions", 23, aqua, True)
    text(1558, 529, "Distance and depth in feet", 17, muted, False, "ra")
    for col, left in enumerate([64, 842]):
        w, h = 718, 390
        top = 603
        if not col:
            img.paste(scan(power, w, h, 90, 102, 3, 17), (left, top))
        else:
            d.rectangle((left, top, left + w, top + h), fill="#0b2130")
        for r in range(90, 103, 2):
            x = left + (r - 90) * (w - 1) / 12
            text(x, top - 10, str(r), 17, muted, False, "mb")
            g.line((x, top, x, top + h), fill=(195, 215, 233, 28))
        for z in [4, 8, 12, 16]:
            y = top + (z - 3) * (h - 1) / 14
            text(left - 9, y, str(z), 17, muted, False, "rm")
            g.line((left, y, left + w, y), fill=(195, 215, 233, 28))
        for i, ((pts, _, _), (r, e, *_)) in enumerate(
            zip(fish(n / 15, 0), targets(n / 15, 0))
        ):
            color = aqua if i < 2 else pink
            x = left + (r * np.cos(np.deg2rad(e)) / ft - 90) * (w - 1) / 12
            y = top + (r * np.sin(np.deg2rad(e)) / ft - 3) * (h - 1) / 14
            if col:
                u = left + (np.hypot(pts[:, 0], pts[:, 1]) / ft - 90) * (w - 1) / 12
                v = top + (pts[:, 2] / ft - 3) * (h - 1) / 14
                d.point(list(zip(u, v)), fill=color)
                text(
                    x - 80,
                    y,
                    ["105 cm pike", "72 cm walleye", "115 cm pike"][i],
                    16,
                    color,
                    True,
                    "rm",
                )
            else:
                for sign in [-1, 1]:
                    d.line((x + sign * 14, y, x + sign * 27, y), fill=color, width=2)
    return img


def run(clean=False):
    base = np.load(CACHE / "base.npy")
    if clean:
        from five_clean import filtered

        base = filtered()
    seq = np.load(CACHE / "ping.npy")
    assert len(seq) == 120
    sel = (m.RANGE >= 27.5) & (m.RANGE <= 31.5)
    for marked in [False, True]:
        name = "reference" if marked else "forward"
        if clean:
            name += "_clean"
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
            "1600x1080" if marked else "1600x720",
            "-r",
            "15",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / f"{name}.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for n, q in enumerate(seq):
                base[: len(q), sel] = q
                image = frame(base, n, marked)
                if n == 4:
                    image.save(OUT / f"{name}.png")
                proc.stdin.write(image.tobytes())
        if proc.returncode:
            raise RuntimeError(proc.returncode)


if __name__ == "__main__":
    run()
    run(True)
