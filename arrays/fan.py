"""Receive imaging from independently clipped, noisy segment samples."""

from functools import lru_cache

import numpy as np

import adaptive as a
from fan_capture import ROOT, TIME, TX, patterns
from flash import GRID, SIGMA, K, delta, estimate, freq, limiter, pulse

GAP = np.arange(0.225, 1.576, 0.075)
X = np.array([-0.15, 0, 0.15])
SPEED = np.arange(-4, 5) * 0.0025 / 0.06
BINS = np.argsort(freq)[:-1].reshape(4, -1)
FC = freq[BINS].mean(1)
lags = np.arange(-64, 65) * 0.0025
ft = np.exp(2 * K * (freq[:, None] - 455000) * lags).astype("complex64")
RANGE = np.arange(len(lags))
IDX = (
    RANGE + np.rint(SPEED[:, None, None] * TIME[None, :, None] / 0.0025).astype(int)
).clip(0, len(lags) - 1)
PHASE = np.exp(-2j * np.pi * np.arange(8)[:, None] * np.arange(5) / 8).astype(
    "complex64"
)


def load(name, seed, tilt=0.22):
    with np.load(ROOT / f"{name}_{seed}_{tilt}.npz") as p:
        return p["raw"], p["truth"]


def acquire(raw, seed, energy=8, limit=0.25):
    rng = np.random.default_rng(760000 + seed)
    shape = raw[:, 0].shape
    noise = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * SIGMA / np.sqrt(2)
    ref = pulse("linear") * np.sqrt(energy / 40)
    pair = []
    for signal in (raw[:, 0], raw[:, 0] + raw[:, 1]):
        q = signal * ref[None, :, None, None] + noise
        y, c = limiter(q.transpose(1, 0, 2, 3).reshape(len(freq), -1), limit)
        pair.append(
            (y.reshape(len(freq), *shape[:1], *shape[2:]).astype("complex64"), c)
        )
    return pair


@lru_cache(None)
def look(name, tilt):
    w = np.stack(
        [patterns(name, i, tilt)[np.abs(GRID[:, None] - X).argmin(0)] for i in range(5)]
    )
    return (w.conj() / np.linalg.norm(w, axis=-1, keepdims=True)).astype("complex64")


def align(y):
    # Use a first segment of the middle ping for coarse bearing. Strip the estimated
    # rock's frequency-dependent phase before learning interference modes.
    v = estimate(y[:, 2, :, 0])
    depth = 40 * np.sin(np.arcsin(v) + np.deg2rad(20)) - GAP
    u = np.sin(np.arcsin(depth / 40) - np.deg2rad(20))
    path = delta(TX[:, None], v) + delta(a.Z, v)
    offset = (
        delta(TX[None, :, None], u[:, None, None]) + delta(a.Z, u[:, None, None]) - path
    )
    phase = np.exp(K * freq[:, None, None] * path).astype("complex64")
    steering = np.exp(K * FC[:, None, None, None] * offset).astype("complex64")
    return y * phase[..., None], steering, depth


def suppress(y, mode):
    if mode == "plain":
        return y
    if mode == "spatial":
        z = y.transpose(0, 1, 3, 2).reshape(-1, 12)
    else:
        z = y.reshape(len(freq), -1)
    cov = z.conj().T @ z / len(z)
    cov.flat[:: len(cov) + 1] += SIGMA**2
    r = z @ np.linalg.inv(cov) * SIGMA**2
    if mode == "spatial":
        return r.reshape(len(freq), 5, -1, 12).transpose(0, 1, 3, 2)
    return r.reshape(y.shape)


def reconstruct(y, steering, w):
    # Adjoint of the banded propagation model over range, depth and azimuth.
    z = (y * pulse("linear").conj()[:, None, None, None])[BINS]
    comp = z.reshape(4, 180, -1).transpose(0, 2, 1) @ ft[BINS]
    comp = comp.reshape(4, 5, 12, -1, len(lags))
    field = (steering.transpose(0, 2, 1, 3) @ comp.reshape(4, 5, 12, -1)).sum(0)
    field = field.reshape(5, len(GAP), -1, len(lags))
    return (w[:, None] @ field).transpose(1, 2, 0, 3)


def tracks(field):
    # angle, look, speed, time, range
    return field[:, :, np.arange(5)[None, :, None], IDX]


def peak(m, depth):
    i, _j, _k, r = np.unravel_index(m.argmax(), m.shape)
    return [m.max() / m.mean(), 40 + lags[r], depth[i] * (1 + lags[r] / 40)]


def candidates(field, d):
    # Estimate each beam's background from the recording, independently of labels.
    scale = np.mean(abs(field) ** 2, axis=(2, 3), keepdims=True) ** 0.5
    norm = field / scale
    t = tracks(norm)
    p = abs(t) ** 2
    amp = p.sum(3)
    synth = abs(PHASE @ t) ** 2 / 5
    coherent = synth.max(3)
    joint = amp + coherent
    maps = [p[:, 1:2, :1, 2], p[:, :, :1, 2], amp, coherent, joint]
    scores = joint.copy()
    feats = []
    beams = []
    for _ in range(6):
        i, j, k, r = np.unravel_index(scores.argmax(), scores.shape)
        b = synth[i, j, k, :, r].argmax()
        # Phase-align the local voltage patch from adjacent vertical looks.
        ri = IDX[k, :, r]
        patch = norm[
            np.clip(i + np.arange(-1, 2), 0, len(d) - 1)[:, None], j, np.arange(5), ri
        ]
        beams.append((patch * PHASE[b]).flatten())
        a0 = amp[i, j, k, r]
        q = joint[i, j, k]
        feats.append(
            [
                40 + lags[r],
                d[i] * (1 + lags[r] / 40),
                GAP[i],
                lags[r],
                SPEED[k],
                X[j],
                a0,
                coherent[i, j, k, r],
                coherent[i, j, k, r] / a0,
                scores.max(),
                q.mean(),
                q.std(),
                q[max(0, r - 2) : r + 3].mean(),
                joint[i, j, :, r].mean(),
                joint[:, j, k, r].mean(),
                joint[i, :, k, r].mean(),
                *p[i, j, k, :, r],
                scale[i, j, 0, 0],
                scale.mean(),
            ]
        )
        scores[max(0, i - 2) : i + 3, :, :, max(0, r - 4) : r + 5] = 0
    return [peak(m, d) for m in maps], feats, beams


METHODS = ["plain", "spatial", "center", "fan", "motion", "virtual", "joint"]


def process(y, name, tilt, ablate):
    z, s, d = align(y)
    w = look(name, tilt)
    base = []
    if ablate:
        for mode in ["plain", "spatial"]:
            f = reconstruct(suppress(z, mode), s, w)
            base.append(peak(abs(f[:, :, 2:3]) ** 2, d))
    field = reconstruct(suppress(z, "full"), s, w)
    peaks, feats, beams = candidates(field, d)
    return base + peaks, feats, beams
