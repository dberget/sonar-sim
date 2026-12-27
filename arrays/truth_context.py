"""Add a wide, forward-looking overview around the original simulated local gate."""

import tempfile

import numpy as np

from hybrid_motion import (
    ALTERNATE,
    FORWARD,
    LAYOUT,
    OUT,
    SCENES,
    arr,
    echo,
    idx,
    p,
    targets,
    weight,
)
from random_lakes import KINDS, sector
from sun_bench import INDEX
from transmit468 import SIGMA

FT = 0.3048


def wide_scene(kind, seed):
    chunks, bed = sector(kind, seed)
    # The original scenes stop at the range gate. Extend only the bed outside.
    rng = np.random.default_rng(seed + 501)
    y = rng.uniform(-4, 48, 240000)
    x = rng.uniform(-0.23, 0.23, len(y)) * np.hypot(y, 4)
    d = bed(x, y)
    z = d + rng.normal(0, 0.025, len(x))
    xyz = np.column_stack([x, y, z])
    r = np.linalg.norm(xyz, axis=1)
    extra = (r < 27.45) | (r > 31.55)
    return chunks + [(xyz[extra], rng.normal(0, 0.0026, extra.sum()), "bed")]


def overview(lib, scene):
    spin = scene != "hold"
    kind = scene if spin else "rocks"
    seed = 136000 + KINDS.index(kind) * 100
    chunks = wide_scene(kind, seed)
    p.RPM = 10 if spin else 0
    from suppress import banks, powers, render

    blocks = list(banks())
    cal = np.random.default_rng(181)
    gain = 10 ** (cal.normal(0, 0.1, 468) / 20) * np.exp(
        1j * np.deg2rad(cal.normal(0, 0.8, 468))
    )
    g = 8192 * np.clip((INDEX * p.C / p.FS / 20) ** 2, 0.1, 25)
    buf = []
    base = None
    for n in range(-4, 5) if spin else range(120):
        dt = n / 15
        heading = dt * 6 * p.RPM
        a = np.deg2rad(heading)
        if base is None or spin:
            rot = np.array(
                [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]
            )
            base = p.record(
                lib, [(xyz @ rot, w, k) for xyz, w, k in chunks], rpm=p.RPM, arr=arr
            )[:, INDEX]
        sig = base.astype(complex)
        for rr, el, az, phase, ts in targets(dt, heading):
            sig[:, idx] += weight(ts) * echo(rr, el, az, phase, INDEX[idx] / p.FS, arr)
        rng = np.random.default_rng([seed, n + 100, 983])
        noise = SIGMA * (rng.normal(size=sig.shape) + 1j * rng.normal(size=sig.shape))
        rng = np.random.default_rng([seed, n + 100])
        noise[:, idx] = SIGMA * (
            rng.normal(size=(468, len(idx))) + 1j * rng.normal(size=(468, len(idx)))
        )
        iq = (sig * gain[:, None] + noise) * g
        v = (
            (
                np.rint(iq.real).clip(-2048, 2047)
                + 1j * np.rint(iq.imag).clip(-2048, 2047)
            )
            / g
        ).astype("F")
        _, power = powers(v, blocks)
        buf.append(np.clip((render(power) + 125) * 2, 0, 255).astype("uint8"))
    np.save(OUT / f"wide_{scene}.npy", buf)


if __name__ == "__main__":
    assert LAYOUT == "chirp" and FORWARD and not ALTERNATE
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        for s in SCENES + ["hold"]:
            overview(lib, s)
            print(s, flush=True)
