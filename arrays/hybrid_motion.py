"""Simulate time sequences in a 3 m range gate with the same pulse and three layouts."""

import tempfile

import numpy as np

import ping468 as p
from lake_sweep import ALTERNATE, FORWARD, LAYOUT, arr, g, idx, t
from live468 import INDEX
from random_lakes import KINDS, sector
from sonar_frames import products
from sonar_images import align, fusion, gated
from sun_trials import echo
from transmit468 import SIGMA, weight

OUT = p.m.OUT / "hybrid" / "clips"
SCENES = ["open", "rocks", "weeds", "surface", "timber"]
LAYOUTS = ["regular146", "chirp", "sunflower"]


def targets(dt, heading):
    """The injected scatterers A, B and C in the current transmit frame."""
    r = 29.35 + 0.50 * np.sin(1.08 * dt)
    el = 5.65 + 0.92 * np.sin(1.6 * dt)
    az = -heading + 1.7 * np.sin(0.91 * dt)
    off = np.rad2deg(p.D / (2 * r))
    return [
        (r, el - off, az, 0.7, -51),
        (r, el + off, az + 0.48, 2.35, -53),
        (
            30.38 - 0.27 * np.sin(1.4 * dt),
            7.31 + 0.39 * np.sin(2.2 * dt),
            -heading - 4,
            1.7,
            -54,
        ),
    ]


def simulate(lib, kind, spin):
    p.RPM = 10 if spin else 0
    seed = 136000 + KINDS.index(kind) * 100
    chunks, _ = sector(kind, seed)
    base = None
    cal = np.random.default_rng(181)
    gain = (
        10 ** (cal.normal(0, 0.1, 468) / 20)
        * np.exp(1j * np.deg2rad(cal.normal(0, 0.8, 468)))
    )[: len(arr)]
    prev = old = None
    frames = []
    for n in range(-5, 5) if spin else range(-1, 120):
        dt = n / 15
        heading = dt * 6 * p.RPM
        a = np.deg2rad(heading)
        if base is None or spin:
            rot = np.array(
                [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]
            )
            base = p.record(
                lib, [(xyz @ rot, w, k) for xyz, w, k in chunks], rpm=p.RPM, arr=arr
            )[:, INDEX[idx]]
        signal = base
        for r, el, az, phase, ts in targets(dt, heading):
            signal = signal + weight(ts) * echo(r, el, az, phase, t, arr)
        rng = np.random.default_rng([seed, n + 100])
        noise = (
            SIGMA
            * (rng.normal(size=(468, len(t))) + 1j * rng.normal(size=(468, len(t))))[
                : len(arr)
            ]
        )
        iq = (signal * gain[:, None] + noise) * g
        x = (
            (
                np.rint(iq.real).clip(-2048, 2047)
                + 1j * np.rint(iq.imag).clip(-2048, 2047)
            )
            / g
        ).astype("F")
        im, c = products(x)
        if prev is not None:
            cues = old.copy()
            if not spin:
                cues[:, 2] += 4
            shift = align(c, cues)
            mix = fusion(im, prev, shift)
            frames.append(
                [im, gated(mix, c, cues, shift), gated(mix, c, cues, shift, 0.45)]
            )
        prev, old = im, c
    return np.array(frames, dtype="f")


if __name__ == "__main__":
    assert LAYOUT in LAYOUTS and FORWARD and not ALTERNATE
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        for k in SCENES + ["hold"]:
            np.save(
                OUT / f"{LAYOUT}_{k}.npy",
                simulate(lib, k if k != "hold" else "rocks", k != "hold"),
            )
            print(k, flush=True)
