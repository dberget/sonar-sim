"""Closed-loop illumination and blind fish search above randomized rock."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flash import (
    CODES,
    FC,
    IX,
    LIMIT,
    RX,
    SIGMA,
    TIME,
    K,
    V,
    Z,
    ang,
    decode,
    delta,
    estimate,
    freq,
    ft,
    horizontal,
    lags,
    limiter,
    propagate,
    pulse,
    scene,
    steer,
)

CODES["swing2"] = CODES["null"]
SPAN = int(os.environ.get("ADAPT_SPAN", "160"))
SUFFIX = "" if SPAN == 160 else f"_{SPAN}"
ROOT = Path(
    os.environ.get("ADAPT_DIR", "/tmp/lake_adapt") + SUFFIX + ("_v2" if SUFFIX else "")
)


def configure():
    """Configure a dedicated simulation worker including the fixed comparator."""
    global Z, RX
    import flash
    from aperture import geometry

    Z = geometry(12, SPAN)
    flash.Z = Z
    RX = steer(FC[:, None], V[None, :])
    flash.RX = RX


SPLITS = {
    "fit": (210000, 640),
    "tune": (230000, 256),
    "cal": (250000, 512),
    "test": (270000, 768),
}
SPEEDS = np.arange(-2, 3) * 0.005 / 0.06
TRACK = np.arange(len(lags))[None, :] + np.arange(-2, 3)[:, None]
GRID_DEPTH = 40 * np.sin(ang)


def draw(seed, *, rough=False):
    rng = np.random.default_rng(400000 + seed)
    r, x, z, amp, depth, dist = scene(seed, "coincident")
    rock = 40 + rng.uniform(-0.05, 0.05)
    size = rng.integers(1, 5)
    r[0] = rock
    z[0] = depth - rng.uniform(0.33, 0.65)
    x[0] = rng.uniform(-0.10, 0.10)
    amp[0] = 10 ** (rng.uniform(12, 18) / 20) * np.exp(2j * np.pi * rng.random())
    for i in range(1, size):
        r[i] = rock + rng.uniform(-0.02, 0.02)
        z[i] = z[0] + rng.uniform(-0.20, 0.20)
        x[i] = x[0] + rng.uniform(-0.1, 0.1)
        amp[i] = (
            abs(amp[0]) * rng.uniform(0.1, 0.45) * np.exp(2j * np.pi * rng.random())
        )
    same = int(seed % 2 == 0)
    center = rock if same else rock + rng.uniform(-0.08, 0.08)
    gap = rng.uniform(0.30, 1.10)
    height = z[0] - gap
    lateral = rng.uniform(-0.18, 0.18)
    radial, along, up = rng.uniform(-1, 1, 3) * [0.15, 0.2, 0.12]
    ts = rng.uniform(-58, -52)
    amp[-2] *= 10 ** ((ts + 55) / 20)
    noise = (
        (rng.normal(size=(3, len(freq), 12)) + 1j * rng.normal(size=(3, len(freq), 12)))
        * SIGMA
        / np.sqrt(2)
    )
    ch = 10 ** (rng.normal(0, 0.4, 12) / 20) * np.exp(
        1j * np.deg2rad(rng.normal(0, 3, 12))
    )
    tx = 10 ** (rng.normal(0, 0.5) / 20) * np.exp(1j * np.deg2rad(rng.normal(0, 5)))
    if rough:
        # Change only rock scattering, keeping paired fish, channel and noise draws.
        rr = np.random.default_rng(660000 + seed)
        radius = rr.uniform(0.25, 0.50)
        cz = depth - 0.30 * radius
        origin = np.array([x[0], np.sqrt((rock + radius) ** 2 - x[0] ** 2 - cz**2), cz])
        u = rr.normal(size=(4000, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        points = origin + radius * u * (1 + 0.02 * rr.normal(size=(4000, 1)))
        cosine = -u @ (origin / np.linalg.norm(origin))
        active = (points[:, 2] < depth) & (cosine > 0)
        points = points[active]
        weights = rr.normal(size=len(points)) * cosine[active]
        weights *= np.linalg.norm(amp[:size]) / np.linalg.norm(weights)
        r = np.r_[np.linalg.norm(points, axis=1), r[size:]]
        x = np.r_[points[:, 0], x[size:]]
        z = np.r_[points[:, 2], z[size:]]
        amp = np.r_[weights, amp[size:]]
    truth = np.array([center, height, same, size, gap, lateral, radial, ts])
    return (r, x, z, amp, depth, dist), truth, (along, up), tx, ch, noise, rng


def simulate(seed, name, *, rough=False, segments=False):
    data, truth, motion, tx, ch, noise, rng = draw(seed, rough=rough)
    r, x, z, amp, depth, dist = data
    center, height, _, _, _, lateral, radial, _ = truth
    along, up = motion
    parts = []
    for dt in TIME:
        r[-2] = center + radial * dt
        z[-2] = height + up * dt
        x[-2] = lateral + along * dt
        data = (r, x, z, amp, depth, dist)

        def path(p, pattern, data=data, dt=dt):
            return propagate(data, p, dt, True, 12, horizontal=pattern, positions=Z)[:2]

        if segments:
            from flash import GRID, segment_patterns

            drive, rx = segment_patterns(name, dt)
            gain = drive * np.sqrt(min(1.0, 2 / rx.shape[1]))
            frames = [
                np.stack([path(p, (GRID, gain * col)) for col in rx.T], axis=-1)
                for p in (-0.04, 0.04)
            ]
        else:
            frames = [path(p, horizontal(name, dt)) for p in (-0.04, 0.04)]
        frames[1] *= tx
        parts.append(frames)
    if segments:
        shape = (12, rx.shape[1])
        ch = 10 ** (rng.normal(0, 0.4, shape) / 20) * np.exp(
            1j * np.deg2rad(rng.normal(0, 3, shape))
        )
        shape = (3, len(freq), *shape)
        noise = (
            (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * SIGMA / np.sqrt(2)
        )
    a = np.asarray(parts, dtype="complex64") * ch.astype("complex64")
    return a[:, :, 0], a[:, :, 1], noise.astype("complex64"), truth


def reject(x, a):
    return (
        x
        - a * ((x * a.conj()).sum(1) / np.maximum((abs(a) ** 2).sum(1), 1e-15))[:, None]
    )


def mix(f, direction):
    if direction is None:
        return 1, 0
    return 0.5**0.5, -(0.5**0.5) * np.exp(
        K * f * (delta(0.04, direction) - delta(-0.04, direction))
    )


def fire(raw, n, direction, code, energy, limit=LIMIT):
    a, b = mix(freq[:, None], direction)
    return limiter(
        (raw[0] * a + raw[1] * b) * pulse(code)[:, None] * np.sqrt(energy / 8) + n,
        limit,
    )


def projections(y, v):
    a = steer(freq, np.asarray(v))
    theta = np.arcsin(v) + np.deg2rad(20)
    mirror = -np.arctan2(40 * np.sin(theta) + 0.5, 40 * np.cos(theta))
    b = reject(steer(freq, np.sin(mirror - np.deg2rad(20))), a)
    t = reject(reject(a * Z, a), b)
    r = reject(reject(y, a), b)
    return r, reject(r, t)


def images(pair, direction, code):
    ref = pulse(code)
    x = (np.stack(pair) * ref.conj()[None, :, None])[:, IX]
    comp = x.transpose(0, 1, 3, 2) @ ft[IX]
    a, b = mix(FC[:, None], direction)
    pat = a * np.exp(-K * FC[:, None] * delta(-0.04, V)) + b * np.exp(
        -K * FC[:, None] * delta(0.04, V)
    )
    m = RX * pat[..., None]
    gains = (abs(ref[IX]) ** 2).sum(1)
    norm = (gains[:, None] * (abs(m) ** 2).sum(2)).sum(0)
    field = (m.conj() @ comp).sum(1)
    return abs(field) ** 2 / np.maximum(norm[:, None], 1e-10) / SIGMA**2


def adaptive(frames, noise, *, single=False, limit=LIMIT):
    def receive(i, d, code, energy):
        y, c = fire(frames[i], noise[i], d, code, energy, limit)
        return y, c, d

    return process(receive, single)


def process(receive, single=False):
    # Replay may use different receive weights. Always use the actual TX command.
    y, rate, _ = receive(0, None, "linear", 0.5)
    v = estimate(y)
    first = projections(y, v)
    # Compare residual angular energy against calibrated thermal noise.
    spread = np.sqrt(max(0, np.mean(abs(first[0]) ** 2) / SIGMA**2 - 10 / 12))
    # Signed displacement of strong returns across the two halves of the pilot.
    low, high = [
        estimate(y * np.where(mask, 1.0, 0.0)[:, None])
        for mask in (freq < 455000, freq >= 455000)
    ]
    drift = np.clip((high - low) / 2, -0.001, 0.001)
    step = np.clip(0.001 + 0.001 * spread, 0.001, 0.003)
    d2 = v - step - drift
    if single:
        d2 = None
    y2, c2, d2 = receive(1, d2, "linear", 2.5)
    second = projections(y2, v)
    # Re-lock to the weighted pilot and illuminated-side bearing on a bright rock.
    v2 = estimate(y2)
    adjust = np.clip(v2 - v, -0.0015, 0.0015)
    d3 = v + step + adjust * 0.5 + drift
    if c2 > 0.025:
        d3 = v + adjust * 0.75
    if single:
        d3 = None
    y3, c3, d3 = receive(2, d3, "down", 5.0)
    third = projections(y3, v)
    im = np.stack(
        [
            images(first, None, "linear"),
            images(second, d2, "linear"),
            images(third, d3, "down"),
        ]
    )
    # Search five constant radial velocities. Require support at the center epoch.
    track = np.stack(
        [
            im[0][:, :, TRACK[::-1].clip(0, 64)],
            np.broadcast_to(im[1][:, :, None, :], (2, len(ang), 5, 65)),
            im[2][:, :, TRACK.clip(0, 64)],
        ]
    )
    confidence = np.sqrt([0.5, 2.5, 5]) / (1 + 50 * np.array([rate, c2, c3]))
    power = (track * confidence[:, None, None, None, None]).sum(0) / confidence.sum()
    gap = 40 * np.sin(np.arcsin(v) + np.deg2rad(20)) - GRID_DEPTH
    allow = (gap > 0.25) & (gap < 1.5)
    # Extract peaks from both the narrow and widened rejection patterns.
    features = []
    for p in (0, 1):
        scores = power[p].copy()
        scores[~allow] = 0.0
        for _ in range(4):
            i, j, k = np.unravel_index(scores.argmax(), scores.shape)
            sub = power[:, allow]
            values = [
                gap[i],
                lags[k],
                SPEEDS[j],
                v,
                spread,
                step,
                drift,
                adjust,
                rate,
                c2,
                c3,
                abs(v - v2),
            ]
            for m in [0, 1]:
                a = power[m, i, j, k]
                line = power[m, :, j, k]
                env = power[m, i, :, k]
                around = power[m, i, j]
                values.extend(
                    [
                        a,
                        a / (line.max() + 1e-6),
                        a / (around.mean() + 1e-6),
                        a / (power[m].max() + 1e-6),
                        a / (env[2] + 1e-6),
                        a / (sub[m].mean() + 1e-6),
                        sub[m].max(),
                        sub[m].mean(),
                        np.mean(line[abs(gap) < 0.23]),
                    ]
                )
                for t in range(3):
                    frame = track[t, m, :, j]
                    vals = frame[i, max(0, k - 1) : k + 2]
                    values.extend(
                        [
                            frame[i, k],
                            vals.max(),
                            frame[:, k].max(),
                            frame[i].max(),
                            frame[allow].mean(),
                        ]
                    )
            features.append((40 + lags[k], (40 + lags[k]) * np.sin(ang[i]), *values))
            scores[max(0, i - 1) : i + 2, :, max(0, k - 2) : k + 3] = 0
    return np.nan_to_num(np.array(features))


def job(args):
    name, split, first, n = args
    dest = ROOT / f"{name}_{split}_{first}.npz"
    if dest.exists():
        return
    rows = []
    base = []
    labels = []
    for seed in range(first, first + n):
        bed, fish, noise, truth = simulate(seed, name)
        labels.append(truth)
        for raw in (bed, bed + fish):
            rows.append(adaptive(raw, noise))
            if split != "fit":
                base.append(decode(raw, noise, "swing2", LIMIT, track=True)[:3])
    np.savez(dest, x=np.stack(rows), fixed=np.asarray(base), truth=np.stack(labels))


def generate(splits):
    ROOT.mkdir(exist_ok=True)
    todo = [
        (name, sp, start + k, 32)
        for sp in splits
        for start, n in [SPLITS[sp]]
        for k in range(0, n, 32)
        for name in "AB"
    ]
    with ProcessPoolExecutor(max_workers=6, initializer=configure) as pool:
        for i, _ in enumerate(pool.map(job, todo)):
            print(i + 1, len(todo), todo[i], flush=True)


if __name__ == "__main__":
    import sys

    generate(sys.argv[1:] or list(SPLITS))
