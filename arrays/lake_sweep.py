"""Compare fixed and data-driven spatial clutter rejection on matched pings."""

import csv
import os
import sys
import tempfile
from functools import lru_cache

import numpy as np

import ping468 as p
from hybrid_geometry import DESIGNS, layout
from live468 import INDEX
from multifocus import MultiFocus
from random_lakes import KINDS, sector
from sun_trials import echo
from sunfit468 import wave
from sunflower468 import geometry
from transmit468 import ALTERNATE, FORWARD, SIGMA, weight

idx = np.flatnonzero((p.RANGES >= 28) & (p.RANGES < 31))
rs = p.RANGES[idx]
t = INDEX[idx] / p.FS
g = 8192 * (t * p.C / 20) ** 2
LAYOUT = os.environ.get("SONAR_LAYOUT", "sunflower")
ORIGINAL = LAYOUT == "original468"
arr = p.m.layout(8, 2, 146) if ORIGINAL else geometry("180x32@256")
IMAGE_OUT = p.m.OUT / "original468" if ORIGINAL else p.m.OUT
if LAYOUT in DESIGNS:
    arr = layout(LAYOUT)
    IMAGE_OUT = p.m.OUT / "hybrid" / LAYOUT
IMAGE_OUT.mkdir(parents=True, exist_ok=True)
angles = np.arange(8, 22, 0.5)
bank = (
    wave(arr, rs.mean(), angles[:, None], np.arange(-12, 13, 3)[None, :])
    .conj()
    .reshape(-1, len(arr))
    .astype("F")
)


def bottom(x):
    # Median across separated range cells downweights localized strong returns.
    power = abs(bank @ x[:, ::6]) ** 2
    levels = power.reshape(len(angles), 9, -1).mean(1)
    peaks = angles[
        np.array(
            [
                np.median(block, axis=1).argmax()
                for block in np.array_split(levels, 3, axis=1)
            ]
        )
    ]
    center = angles[np.median(levels, axis=1).argmax()]
    # Quantize to allow dictionary reuse. Limit the influence of isolated clutter.
    if np.ptp(peaks) >= 1:
        center = np.round(peaks.max() + peaks.min()) / 2
        return center, True
    return center, False


@lru_cache(18)
def fit(center, extra=0, broad=False):
    band = None if center is None else center + np.arange(-1.4, 1.41, 0.35)
    if broad:
        band = center + np.arange(-2.1, 2.11, 0.35)
    if extra:
        band = np.r_[band, np.arange(-1.45, extra, 0.45)]
    return MultiFocus(rs, arr, True, band)


@lru_cache(14)
def surface_bank(center):
    f = fit(center)
    b = (
        wave(
            arr,
            rs.mean(),
            np.arange(-1.5, 2.1, 0.5)[:, None],
            np.arange(-12, 13, 3)[None, :],
        )
        .reshape(-1, len(arr))
        .astype("F")
        @ f.w.T
    )
    return (b / np.linalg.norm(b, axis=1)[:, None]).conj()


def surface(x, center):
    f = fit(center)
    y = f.w @ f.focus(x)[:, ::5]
    power = abs(surface_bank(center) @ y) ** 2
    q = np.median(power.reshape(-1, 9, y.shape[1]).mean(1), axis=1) / max(
        1e-20, np.median((abs(y) ** 2).mean(0))
    )
    return (2.4 if q[5:].max() > 2 else 0.5) if q.max() > 3 else 0


def pulse_ok(f, x, i, a):
    # Project onto the fitted directions and check the range envelope.
    if i < 5 or i + 5 >= len(rs):
        return False
    steering = wave(arr, rs.mean(), a, f.pair_az).astype("F") @ f.w.T
    y = steering.conj() @ f.w @ (f.phase[:, i - 5 : i + 6] * x[:, i - 5 : i + 6])
    ref = np.exp(
        -0.5
        * (
            (np.arange(-5, 6)[None, :] - np.arange(-1, 1.1, 0.5)[:, None])
            * 0.025
            / (p.SIG * p.C / 2)
        )
        ** 2
    )
    power = abs(y @ ref.T) ** 2
    return (power.sum(0) / (ref**2).sum(1)).max() > 0.90 * (abs(y) ** 2).sum()


def captures(lib, kind, seed, reps, previous=False):
    chunks, bed = sector(kind, seed)
    if previous:
        yaw = np.deg2rad(6 * p.RPM / 15)
        rot = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        )
        chunks = [(xyz @ rot, w, k) for xyz, w, k in chunks]
    lake = p.record(lib, chunks, arr=arr)[:, INDEX[idx]]
    rng = np.random.default_rng(seed + 100000)
    u = rng.uniform
    gain = 10 ** (rng.normal(0, 0.1, 256) / 20) * np.exp(
        1j * np.deg2rad(rng.normal(0, 0.8, 256))
    )
    # Preserve original target and 256-channel noise sequences across layouts.
    extra = np.random.default_rng([seed, 307])
    n = len(arr) - 256
    if n:
        gain = np.r_[
            gain,
            10 ** (extra.normal(0, 0.1, n) / 20)
            * np.exp(1j * np.deg2rad(extra.normal(0, 0.8, n))),
        ]
    shape = (256, len(t))
    for j in range(reps):
        r, az, el = u(28.5, 30.8), u(-6, 6), u(4, 8)
        delta = u(-1, 1)
        ratio = 10 ** (-u(0, 3) / 20)
        ph = u(0, 2 * np.pi, 2)
        if previous:
            motion = np.random.default_rng([seed, j, 417])
            vr, vz, vx = motion.uniform([-0.65, -0.3, -0.4], [0.65, 0.3, 0.4])
            az += 6 * p.RPM / 15 - np.rad2deg(vx / (15 * r))
            el -= np.rad2deg(vz / (15 * r))
            r -= vr / 15
        offset = np.rad2deg(p.D / (2 * r))
        pair = echo(r, el - offset, az, ph[0], t, arr) + ratio * echo(
            r, el + offset, az + delta, ph[1], t, arr
        )
        single = echo(r, el, az, ph[0], t, arr)
        noise = SIGMA * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        if previous:
            gen = np.random.default_rng([seed, j, 81, int(ALTERNATE)])
            noise = SIGMA * (gen.normal(size=shape) + 1j * gen.normal(size=shape))
        if n:
            other = np.random.default_rng([seed, j, 725, int(previous), int(ALTERNATE)])
            noise = np.vstack(
                (
                    noise,
                    SIGMA
                    * (
                        other.normal(size=(n, len(t)))
                        + 1j * other.normal(size=(n, len(t)))
                    ),
                )
            )
        for count, ts in [(0, -55), (1, -45), (1, -55), (2, -45), (2, -55)]:
            iq = (
                (lake + weight(ts) * (pair if count == 2 else count * single))
                * gain[:, None]
                + noise
            ) * g
            x = (
                (
                    np.rint(iq.real).clip(-2048, 2047)
                    + 1j * np.rint(iq.imag).clip(-2048, 2047)
                )
                / g
            ).astype("F")
            yield j, count, ts, r, az, el, x, round(float(bed(0, 29)), 3)


def trials(lib, kind, seed, reps):
    for j, count, ts, r, az, el, x, depth in captures(lib, kind, seed, reps):
        center, broad = bottom(x)
        extra = surface(x, center)
        for mode, c in [("fixed", None), ("adaptive", center)]:
            f = fit(c, extra if c else 0, broad if c else False)
            hit = split = rawhit = rawsplit = 0
            got = False
            for i, a, d in f.run(x):
                near = abs(rs[i] - r) < 0.1
                got |= near
                if d < 3:
                    continue
                sep = np.deg2rad(a[1] - a[0]) * rs[i]
                match = near and abs(sep - p.D) < 0.07 and abs(a.mean() - el) < 0.45
                rawhit |= int(match)
                rawsplit |= int(0.2 < sep < 0.6)
                if c and (a.min() < 2.6 or a.max() > 8.9 or not pulse_ok(f, x, i, a)):
                    continue
                if match:
                    hit = 1
                if 0.2 < sep < 0.6:
                    split = 1
            yield [
                kind,
                seed,
                j,
                count,
                ts,
                r,
                az,
                el,
                mode,
                center,
                extra,
                depth,
                int(got),
                hit,
                split,
                int(broad),
                rawhit,
                rawsplit,
            ]


def run(label, seeds, reps, part=0, parts=1):
    assert FORWARD and not ALTERNATE
    with (
        tempfile.TemporaryDirectory() as td,
        (p.m.OUT / f"lakes_{label}_{part}.csv").open("w") as file,
    ):
        lib = p.m.build(td, "ping468.cpp")
        w = csv.writer(file)
        w.writerow(
            [
                "kind",
                "seed",
                "draw",
                "count",
                "ts",
                "range",
                "az",
                "el",
                "mode",
                "center",
                "extra",
                "depth",
                "acquired",
                "hit",
                "split",
                "broad",
                "rawhit",
                "rawsplit",
            ]
        )
        for i, kind in enumerate(KINDS):
            if i % parts != part:
                continue
            for seed in range(seeds):
                w.writerows(
                    trials(
                        lib,
                        kind,
                        (30000 if label == "dev" else 70000) + 100 * i + seed,
                        reps,
                    )
                )
            file.flush()
            print(kind, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *map(int, sys.argv[4:]))
