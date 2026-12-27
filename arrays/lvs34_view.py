"""Illustrative LiveScope Plus sector simulation, no Garmin recording as input."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageFilter

sys.path.append(str(Path(__file__).resolve().parent.parent))
from mapping import fish3d

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from forward_reference import dirichlet

torch.set_num_threads(2)
C = 1480.0
FT = 0.3048
N = 156
D = 0.146
PITCH = D / N
FREQ = np.linspace(530e3, 1100e3, 5)
POWER = 500.0
DR = 0.025
NR = 1960
DU = 0.0015
NU = 1600
OUT = Path("results")
PALETTE = LinearSegmentedColormap.from_list(
    "copper_sound",
    [
        "#010101",
        "#170800",
        "#512009",
        "#99421b",
        "#cf6a28",
        "#faac47",
        "#ffe590",
        "#fffce1",
    ],
)


def bed(y):
    return FT * (13.5 + 4.8 * np.sin(0.043 * y) + 0.045 * y + 0.22 * np.sin(0.74 * y))


def lake():
    rng = np.random.default_rng(34537)
    y = rng.uniform(-4, 48, 300000)
    x = rng.uniform(-0.23, 0.23, len(y)) * np.hypot(y, 4)
    z = bed(y) + rng.normal(0, 0.022, len(y)) + 0.016 * x
    mud = rng.normal(0, 0.0026, len(y)) * (np.hypot(y, 4) / 10) ** 0.15
    chunks = [(np.column_stack((x, y, z)), mud, "mud")]
    # Synthetic school and isolated suspended fish. Local fish3d provides
    # signed surface contributions from body, spine, skull and swim bladder.
    fish = [
        (0.38, 9.7, 3.36),
        (-0.32, 16.8, 3.98),
        (0.75, 20.4, 3.83),
        (-0.65, 22.7, 4.46),
        (0.15, 28.8, 3.4),
        (0.22, 33.6, 4.42),
        (0.8, 37.0, 4.14),
        (0.65, 40.0, 4.75),
        (0.57, 40.3, 3.8),
    ]
    for i, pt in enumerate(fish):
        p, a = fish3d.make(
            0.36 + 0.08 * (i % 3),
            np.deg2rad(23 + i * 6),
            0.03,
            600 + i,
            n=7000,
            view=tuple(-np.array(pt)),
            kind="bass",
        )
        chunks.append((p.numpy() + pt, a.numpy(), "fish"))
    for y0, z0, size, count in [
        (13.4, 3.9, 0.55, 95),
        (19.3, 4.25, 1.45, 350),
        (24.6, 4.65, 0.72, 75),
    ]:
        p = rng.normal(size=(count, 3)) * [0.41, size * 0.48, 0.16] + [0.1, y0, z0]
        chunks.append((p, rng.normal(0, 0.0036, count), "bait"))
    return chunks


def ray_table(chunks):
    xyz = np.concatenate([p for p, a, k in chunks])
    w = np.concatenate([a for p, a, k in chunks])
    x, y, z = xyz.T
    r = np.linalg.norm(xyz, axis=1)
    theta = np.arctan2(z, y)
    phi = np.arcsin(x / r)
    # Gaussian side fan with half power at 10 degrees.
    w = w * 2 ** (-0.5 * (phi / np.deg2rad(10)) ** 2)
    return r, theta, phi, w


def beam(f, du):
    # Equal-weight 156-element receive response, matched Tx pattern.
    return dirichlet(PITCH * f / C * du, N) ** 2


def sector(ray, cross, axis):
    r, theta, phi, w = ray
    keep = (abs(theta - axis) < np.deg2rad(31)) & (r < (NR - 2) * DR)
    r, t, p, a = [q[keep] for q in (r, theta, phi, w)]
    # Projection onto a tilted line in the face, measured about the housing center.
    q = np.sin(t - np.pi / 4) * np.cos(p) * np.cos(cross) + np.sin(p) * np.sin(cross)
    iq = np.rint(q / DU).astype(int) + NU // 2
    ir = np.rint(r / DR).astype(int)
    hist = iq * NR + ir
    total = np.zeros((NU, NR), np.float32)
    offset = np.arange(-80, 81) * DU
    for f in FREQ:
        # Spherical spreading, freshwater attenuation, and illustrative range
        # compensation. 500 W is the nominal drive scale, not a measured pulse.
        loss = 0.22e-6 * (f / 1000) ** 2
        v = a * np.sqrt(POWER / 500) * (10 / r) ** 2 * 10 ** (-2 * loss * r / 20)
        v *= (r / 10) ** 1.15 * 10 ** (0.04 * r / 20)
        v = v * np.exp(4j * np.pi * f * r / C)
        bins = np.zeros(NU * NR, np.complex64)
        np.add.at(bins, hist, v)
        rows, cols = np.nonzero(bins.reshape(NU, NR))
        y = np.zeros((NU, NR), np.complex64)
        sig = bins.reshape(NU, NR)[rows, cols]
        for step, h in zip(range(-80, 81), beam(f, offset)):
            y[rows + step, cols] += h * sig
        total += abs(y) ** 2 / len(FREQ)
    return total


def scan(ray, deg):
    xx = np.linspace(-10, 150, 2401) * FT
    zz = np.linspace(0, 25, 601) * FT
    r = np.hypot(zz[:, None], xx)
    theta = np.arctan2(zz[:, None], xx)
    image = np.zeros_like(r)
    weight = np.zeros_like(r)
    for orientation in [deg, 0, -deg]:
        one = np.zeros_like(r)
        weight.fill(0)
        for center in [0, 45, 90]:
            cross = np.deg2rad(orientation)
            axis = np.deg2rad(center)
            data = sector(ray, cross, axis)
            take = (abs(theta - axis) < np.deg2rad(26)) & (theta < np.deg2rad(112.5))
            blend = np.clip((26 - abs(np.rad2deg(theta[take] - axis))) / 7, 0, 1)
            weight[take] += blend
            u = NU // 2 + np.sin(theta[take] - np.pi / 4) * np.cos(cross) / DU
            b = r[take] / DR
            i = u.astype(int)
            j = b.astype(int)
            du = u - i
            db = b - j
            one[take] += blend * (
                (1 - du) * ((1 - db) * data[i, j] + db * data[i, j + 1])
                + du * ((1 - db) * data[i + 1, j] + db * data[i + 1, j + 1])
            )
        image += np.log(np.maximum(one / np.maximum(weight, 1e-9), 1.0e-10)) / 3
    image = np.exp(image)
    # Display smoothing in linear amplitude, identical for all crossed layouts.
    raw = np.sqrt(image)
    gray = Image.fromarray(np.uint8(np.clip(raw * 6000, 0, 255)))
    return np.asarray(gray.filter(ImageFilter.GaussianBlur(1.35)), float) / 6000


def plot(images):
    colors = "#dee5ed"
    fig, axes = plt.subplots(
        len(images),
        1,
        figsize=(13, 1.12 + 3.7 * len(images)),
        squeeze=False,
        facecolor="#0a131e",
    )
    fig.subplots_adjust(
        left=0.05,
        right=0.985,
        top=1 - 0.80 / fig.get_figheight(),
        bottom=0.41 / fig.get_figheight(),
        hspace=0.33,
    )
    fig.text(
        0.05,
        1 - 0.29 / fig.get_figheight(),
        "FORWARD   /   LVS34 MODEL",
        color="white",
        size=15,
        weight="bold",
    )
    fig.text(
        0.05,
        1 - 0.51 / fig.get_figheight(),
        "Synthetic returns     •     3 × 156 elements     •     146 mm per array     •     530–1,100 kHz     •     500 W nominal",
        color=colors,
        size=10,
    )
    for ax, (deg, x) in zip(axes[:, 0], images.items()):
        ax.imshow(
            20 * np.log10(x + 1e-8),
            extent=(-10, 150, 25, 0),
            aspect="auto",
            cmap=PALETTE,
            vmin=-71,
            vmax=-28,
            interpolation="bilinear",
        )
        ax.set_xticks(np.arange(0, 151, 10))
        ax.set_yticks(range(0, 26, 5))
        ax.xaxis.tick_top()
        ax.grid(color="white", lw=0.5, alpha=0.16)
        ax.tick_params(colors=colors, length=0, pad=4, labelsize=9)
        ax.set_ylabel("Depth (ft)", color=colors)
        ax.text(
            0.99,
            0.96,
            f"Assumed tilt ±{deg}°",
            ha="right",
            va="top",
            color="#e2edf0",
            transform=ax.transAxes,
            fontsize=10,
        )
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(
        0.05,
        0.13 / fig.get_figheight(),
        "Forward distance in feet     /     40 m = 131.2 ft     /     Illustrative geometry and gain, not a Garmin recording",
        color=colors,
        size=9,
    )
    fig.savefig(
        OUT / ("lvs34_forward.png" if len(images) == 1 else "lvs34_angles.png"), dpi=150
    )
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rays = ray_table(lake())
    images = {}
    for deg in [0, 8, 16]:
        images[deg] = scan(rays, deg)
        print(deg, np.percentile(images[deg], [75, 90, 99, 99.9]), flush=True)
    plot({8: images[8]})
    plot(images)
