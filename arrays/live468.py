"""Single-pulse conventional scan and spatially smoothed bearing spectrum."""

import numpy as np

import ping468 as p
from elements468 import ANGLE, C

A = np.rad2deg(ANGLE)
PITCH = 0.124 / 156
L = 100
FINE = np.linspace(0, 112.5, 2251)


def direction(a):
    return np.sin(np.deg2rad(a - 45))


K = 2 * np.pi * p.F / C
DIC = np.exp(-1j * K * PITCH * np.arange(L)[:, None] * direction(FINE)).astype(
    "F"
) / np.sqrt(float(L))
TAP = (1 + 0.90 * np.cos(np.pi * ((np.arange(156) + 0.5) / 78 - 1))).astype("f")
INDEX = np.rint(p.TIME * p.FS).astype(int)


def bank(full=True, rpm=p.RPM):
    arr = p.ARR if full else p.ARR[p.MIDDLE]
    blocks = []
    for start, stop, step in [
        (0, 30, 3),
        (30, 100, 10),
        (100, 300, 25),
        (300, len(INDEX), 80),
    ]:
        for i in range(start, stop, step):
            j = min(i + step, stop)
            r = p.RANGES[(i + j) // 2]
            yaw = r / C * rpm * np.pi / 30
            q = r * np.stack(
                (
                    -np.cos(ANGLE) * np.sin(yaw),
                    np.cos(ANGLE) * np.cos(yaw),
                    np.sin(ANGLE),
                ),
                1,
            )
            path = np.sqrt(r * r + (arr * arr).sum(1) - 2 * q @ arr.T) - r
            b = np.exp(1j * K * path) * np.tile(TAP, len(arr) // 156) / len(arr)
            blocks.append((i, j, b.astype("F")))
    return blocks


def scan(x, blocks):
    if blocks[0][2].shape[1] == 156:
        x = x[p.MIDDLE]
    samples = x[:, INDEX]
    power = np.empty((len(A), len(INDEX)), dtype="f")
    for i, j, b in blocks:
        power[:, i:j] = abs(b @ samples[:, i:j]) ** 2
    # Coherence factor is applied uniformly, including to weak fish and the bed.
    cf = np.minimum(power / np.maximum((abs(samples) ** 2).mean(0), 1e-20), 1.0)
    return power, power * np.minimum(500 * cf, 1)


def spectrum(x, r):
    # Approximate spherical correction for a forward 0-15 degree detail view.
    u = (np.arange(156) - 77.5) * PITCH
    x = x * np.exp(1j * K * u * u * (1 - direction(7.5) ** 2) / (2 * r))
    windows = np.lib.stride_tricks.sliding_window_view(x, L)[::2]
    h = np.vstack((windows, windows[:, ::-1].conj())).astype("F")
    w, v = np.linalg.eigh(h @ h.conj().T)
    k = np.clip(np.sum(w > max(0.001 * w[-1], 4 * w[-10])), 1, 8)
    basis = (v[:, -k:].conj().T @ h) / np.sqrt(w[-k:, None].clip(1e-20))
    return 1 / np.maximum(1 - (abs(basis @ DIC[:, :301]) ** 2).sum(0), 1e-6)


def peaks(score):
    idx = np.where((score[1:-1] > score[:-2]) & (score[1:-1] > score[2:]))[0] + 1
    idx = idx[(score[idx] >= 10) & (FINE[idx] >= 2) & (FINE[idx] <= 10)]
    if len(idx) < 2:
        return np.array([np.nan, np.nan]), 0.0
    i, j = np.sort(idx[np.argsort(-score[idx])[:2]])
    dip = 10 * np.log10(min(score[i], score[j]) / score[i : j + 1].min())
    return FINE[[i, j]], dip
