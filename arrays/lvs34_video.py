"""Fixed boat replay. Recompute moving scatterers at each ping, cache the bed."""

import subprocess
from functools import lru_cache

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import lvs34_view as s

FPS = 15
SECONDS = 16
W, H = 1600, 720
LEFT, TOP = 64, 111
PW, PH = 1504, 540


def move(chunks, t):
    out = []
    for i, (points, w, kind) in enumerate(chunks):
        p = points.copy()
        if kind == "fish":
            phase = i * 1.36
            p[:, 0] += 0.32 * (np.sin(0.7 * t + phase) - np.sin(phase))
            p[:, 1] += t * [0.42, -0.28, 0.18, -0.33, 0.31, -0.23, 0.27, -0.38, 0.18][
                i
            ] + 0.12 * np.sin(1.6 * t)
            p[:, 2] += 0.22 * (np.sin(0.71 * t + phase) - np.sin(phase))
            if i in [1, 3, 7]:
                p[:, 2] -= 0.88 * np.exp(-(((t - 6 - i * 0.65) / 2.2) ** 2))
            # Body undulation, concentrated toward the tail.
            a = np.deg2rad(23 + i * 6)
            q = (points - points.mean(0)) @ np.array([np.cos(a), np.sin(a), 0])
            flex = (
                0.026
                * np.clip(0.5 + q / 0.42, 0, 1) ** 2
                * np.sin(13 * t - 10 * q + phase)
            )
            p[:, 0] -= flex * np.sin(a)
            p[:, 1] += flex * np.cos(a)
        else:
            phase = np.arange(len(p)) * 2.4
            p[:, 0] += 0.11 * np.sin(3 * t + phase)
            p[:, 1] += (0.17 if i != 10 else -0.12) * t + 0.15 * np.sin(t + phase)
            p[:, 2] += 0.15 * np.sin(t * 0.8 + i) + 0.065 * np.sin(3.5 * t + phase)
        out.append((p, w, kind))
    return out


@lru_cache(None)
def grid():
    x = np.linspace(-10, 150, PW) * s.FT
    z = np.linspace(0, 25, PH) * s.FT
    a = np.arctan2(z[:, None], x)
    b = np.hypot(z[:, None], x) / s.DR
    region = (a < np.deg2rad(26)) & (b > 300) & (b < 1860)
    return region, np.sin(a[region] - np.pi / 4), b[region]


def moving(chunks, t):
    r, theta, phi, w = s.ray_table(move(chunks, t))
    ir = np.rint(r / s.DR).astype(int)
    cols, ci = np.unique(ir, return_inverse=True)
    ix = np.zeros(s.NR, int)
    ix[cols] = np.arange(len(cols)) + 1
    region, sine, b = grid()
    j = b.astype(int)
    keep = (ix[j] + ix[j + 1]) > 0
    db = b[keep] - j[keep]
    l, h = ix[j[keep]], ix[j[keep] + 1]
    votes = np.zeros(len(l))
    freqs = s.FREQ[:, None]
    mag = (
        w
        * (10 / r) ** 0.85
        * 10 ** ((0.04 - 2 * 0.22e-6 * (freqs / 1000) ** 2) * r / 20)
    )
    echoes = mag * np.exp(4j * np.pi * freqs * r / s.C)
    shifts = np.arange(-50, 51)
    kernels = s.beam(freqs, s.DU * shifts)
    for cross in np.deg2rad([8, 0, -8]):
        q = np.sin(theta - np.pi / 4) * np.cos(phi) * np.cos(cross) + np.sin(
            phi
        ) * np.sin(cross)
        iq = np.rint(q / s.DU).astype(int) + s.NU // 2
        ids, inv = np.unique(iq * (len(cols) + 1) + ci + 1, return_inverse=True)
        dest = ids[:, None] + shifts * (len(cols) + 1)
        power = np.zeros((s.NU, len(cols) + 1), np.float32)
        for values, k in zip(echoes, kernels):
            a = np.zeros(len(ids), np.complex64)
            np.add.at(a, inv, values)
            y = np.zeros(power.size, np.complex64)
            np.add.at(y, dest, a[:, None] * k)
            power += abs(y.reshape(power.shape)) ** 2 / len(s.FREQ)
        u = s.NU // 2 + sine[keep] * np.cos(cross) / s.DU
        i = u.astype(int)
        du = u - i
        val = (1 - du) * ((1 - db) * power[i, l] + db * power[i, h]) + du * (
            (1 - db) * power[i + 1, l] + db * power[i + 1, h]
        )
        votes += np.log(np.maximum(val, 1e-12)) / 3
    out = np.zeros((PH, PW), np.float32)
    line = np.zeros(len(b), np.float32)
    line[keep] = np.exp(votes / 2)
    out[region] = line
    return (
        np.asarray(
            Image.fromarray(np.uint8(np.clip(out * 6000, 0, 255))).filter(
                ImageFilter.GaussianBlur(1.05)
            ),
            np.float32,
        )
        / 6000
    )


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(
        str(matplotlib.get_data_path())
        + "/fonts/ttf/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
        size,
    )


def overlay():
    layer = Image.new("RGBA", (W, H), "#09121a")
    d = ImageDraw.Draw(layer)
    d.rectangle((LEFT, TOP, LEFT + PW - 1, TOP + PH - 1), fill=(0, 0, 0, 0))
    d.text((LEFT, 22), "FORWARD   /   LVS34 MODEL", font=font(27, True), fill="#f3f6f8")
    d.text((LEFT + 467, 28), "SIMULATED SONAR", font=font(18, True), fill="#f4ae60")
    d.text(
        (LEFT + PW, 27),
        "150 ft range    •    25 ft depth    •    ±8° assumed tilt",
        anchor="ra",
        font=font(20),
        fill="#b4c7d5",
    )
    for n in range(0, 151, 10):
        x = LEFT + (10 + n) * (PW - 1) / 160
        d.line((x, TOP, x, TOP + PH - 1), fill=(190, 211, 232, 31))
        d.text((x, TOP - 12), str(n), anchor="mb", font=font(18), fill="#dbe6ed")
    for z in range(0, 26, 5):
        y = TOP + z * (PH - 1) / 25
        d.line((LEFT, y, LEFT + PW - 1, y), fill=(190, 211, 232, 32))
        d.text((LEFT - 13, y), str(z), anchor="rm", font=font(18), fill="#dbe6ed")
    x = LEFT + (10 + 40 / s.FT) * (PW - 1) / 160
    d.polygon([(x - 6, TOP), (x + 6, TOP), (x, TOP + 8)], fill="#69dbdc")
    for y in range(TOP + 10, TOP + PH, 15):
        d.line((x, y, x, y + 5), fill=(105, 219, 220, 100))
    d.text((x, TOP + PH + 12), "40 m", font=font(17, True), fill="#69dbdc", anchor="ma")
    d.text(
        (LEFT, 675),
        "3 × 156 elements     /     146 mm arrays     /     530–1,100 kHz",
        font=font(18),
        fill="#b4c7d5",
    )
    return layer


def render():
    s.OUT.mkdir(exist_ok=True)
    chunks = s.lake()
    bed = s.scan(s.ray_table(chunks[:1]), 8)
    bed = np.asarray(Image.fromarray(bed.astype("float32")).resize((PW, PH)))
    hud = overlay()
    lut = np.uint8(255 * s.PALETTE(np.linspace(0, 1, 256))[:, :3])
    path = s.OUT / "lvs34_forward.mp4"
    proc = subprocess.Popen(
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
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    prev = None
    for n in range(FPS * SECONDS):
        t = n / FPS
        echo = moving(chunks[1:], t)
        prev = echo if prev is None else 0.66 * echo + 0.34 * prev
        level = 20 * np.log10(np.hypot(bed, prev) + 1e-8)
        field = Image.fromarray(lut[np.uint8(np.clip((level + 71) * 255 / 43, 0, 255))])
        img = Image.new("RGB", (W, H))
        img.paste(field, (LEFT, TOP))
        img.paste(hud, mask=hud.getchannel("A"))
        d = ImageDraw.Draw(img)
        d.text(
            (LEFT + PW, 675),
            f"{t:05.2f} s",
            anchor="ra",
            font=font(19, True),
            fill="#dbe6ed",
        )
        if n == FPS * 6:
            img.save(s.OUT / "lvs34_preview.png")
        proc.stdin.write(img.tobytes())
        if n % 30 == 0:
            print(n, flush=True)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Video encode failed")


if __name__ == "__main__":
    render()
