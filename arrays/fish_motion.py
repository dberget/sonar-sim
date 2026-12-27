"""Run the fish replays, retaining the full digitized wide-aperture scan."""

import tempfile

import numpy as np

from fish_scene import fish
from hybrid_motion import (
    ALTERNATE,
    FORWARD,
    INDEX,
    KINDS,
    LAYOUT,
    OUT,
    SCENES,
    SIGMA,
    align,
    arr,
    fusion,
    gated,
    idx,
    p,
    products,
    sector,
)
from truth_context import wide_scene

ROOT = OUT.parent / "fish"
CACHE = OUT / "fish"
CACHE.mkdir(exist_ok=True)
ROOT.mkdir(exist_ok=True)


def digitize(sig, seed, n):
    cal = np.random.default_rng(181)
    gain = (
        10 ** (cal.normal(0, 0.1, 468) / 20)
        * np.exp(1j * np.deg2rad(cal.normal(0, 0.8, 468)))
    )[: len(sig)]
    rng = np.random.default_rng([seed, n + 100, 983])
    noise = SIGMA * (rng.normal(size=sig.shape) + 1j * rng.normal(size=sig.shape))
    rng = np.random.default_rng([seed, n + 100])
    noise[:, idx] = (
        SIGMA
        * (rng.normal(size=(468, len(idx))) + 1j * rng.normal(size=(468, len(idx))))[
            : len(sig)
        ]
    )
    g = 8192 * np.clip((INDEX * p.C / p.FS / 20) ** 2, 0.1, 25)
    iq = (sig * gain[:, None] + noise) * g
    return (
        (np.rint(iq.real).clip(-2048, 2047) + 1j * np.rint(iq.imag).clip(-2048, 2047))
        / g
    ).astype("F")


def background(lib, chunks, heading):
    a = np.deg2rad(heading)
    rot = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return p.record(
        lib, [(xyz @ rot, w, k) for xyz, w, k in chunks], rpm=p.RPM, arr=arr
    )[:, INDEX]


def run(lib, scene):
    spin = scene != "hold"
    kind = scene if spin else "rocks"
    seed = 136000 + 100 * KINDS.index(kind)
    p.RPM = 10 if spin else 0
    wide = LAYOUT == "chirp"
    chunks = wide_scene(kind, seed) if wide else sector(kind, seed)[0]
    base = prev = old = None
    frames = []
    if wide:
        full = np.lib.format.open_memmap(
            CACHE / f"raw_{scene}.npy",
            mode="w+",
            dtype="F",
            shape=(9 if spin else 120, len(arr), len(INDEX)),
        )
    for n in range(-5, 5) if spin else range(-1, 120):
        heading = n * 4 if spin else 0
        if spin or base is None:
            base = background(lib, chunks, heading)
        echo = p.record(lib, fish(n / 15, heading), rpm=p.RPM, arr=arr)[:, INDEX]
        x = digitize(base + echo, seed, n)
        im, c = products(x[:, idx])
        if prev is not None:
            if wide:
                full[len(frames)] = x
            cues = old.copy()
            if not spin:
                cues[:, 2] += 4
            shift = align(c, cues)
            mix = fusion(im, prev, shift)
            frames.append(
                [im, gated(mix, c, cues, shift), gated(mix, c, cues, shift, 0.45)]
            )
        prev, old = im, c
    np.save(CACHE / f"{LAYOUT}_{scene}.npy", np.array(frames, dtype="f"))


if __name__ == "__main__":
    assert FORWARD and not ALTERNATE
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        for s in ["hold", *SCENES]:
            run(lib, s)
            print(s, flush=True)
