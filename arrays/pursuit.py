"""Blind along-track and velocity search after independent bed regression per segment."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from sim_motion import doppler
from simultaneous import (
    ANGLES,
    BANDS,
    BIN,
    DEVICE,
    C,
    K,
    Rig,
    bed,
    direct,
    geometry,
    interp,
    paths,
    spectra,
    write,
)
from waves import PASS, N

D = 40
SIG = 5 * 10**-2.5
BEAMS = np.array([-0.32, -0.16, 0, 0.16, 0.32])
SPEEDS = (0.0, -0.6, 0.6)


def gates(mode):
    if mode == "full":
        return ()
    starts = {"regular": [0.01, 0.39, 0.77], "jitter": [0.01, 0.273, 0.77]}[mode]
    return tuple((s, 0.22) for s in starts)


@dataclass(frozen=True)
class Head:
    name: str = "B"
    segments: int = 2
    rows: int = 8
    aim: tuple = (0.0, 0.0)
    mode: str = "full"

    @property
    def length(self):
        return 0.36 if self.name == "B" else 0.24

    @property
    def label(self):
        return f"{self.name}-{self.segments}x{self.rows}-{self.aim[0]},{self.aim[1]}-{self.mode}"


@lru_cache(None)
def layout(rows):
    z = geometry(rows, 120 if rows == 8 else 160)
    if rows > 14:
        gaps = np.maximum(np.diff(z), 0.004)
        z = np.r_[0, gaps.cumsum()]
        z -= z.mean()
    return z


@lru_cache(32)
def bank(h, v):
    refs, mj = spectra(
        h.name,
        "opposed",
        5,
        0,
        D,
        rx_area=h.length / h.segments * 0.003,
        gates=gates(h.mode),
    )
    moving = np.zeros_like(refs)
    moving[:, PASS] = [doppler(x, v) for x in refs]
    result = []
    for j in range(5):
        idx = BIN == j
        q = np.linalg.qr(refs[:, idx].T)[0]
        prod = np.zeros((2, 2, N), complex)
        prod[:, :, idx] = q.T.conj()[:, None, :] * moving[None, :, idx] * np.sqrt(5)
        result.append(np.fft.fft(prod, axis=-1).astype("complex64"))
    return result, mj


@lru_cache(80)
def horizontal(h, j):
    # 8 independently delayed patches per TX. Constant area and total energy.
    x = np.linspace(-1, 1, 1025)

    def integrate(length, count, pos, aim=None):
        u = ((np.arange(96) + 0.5) / 96 - 0.5) * length
        phase = (pos + u) ** 2 - 2 * x[:, None] * (pos + u)
        if aim is not None:
            c = u.reshape(8, -1).mean(1).repeat(12)
            phase -= c * c + 2 * (pos - aim) * c
        y = np.exp(-K * BANDS[j] * phase / (2 * D))
        return y.reshape(len(x), count, -1).mean(2)

    shift = 1.5 * D / C
    tx = np.stack([integrate(0.1, 1, -shift, a)[:, 0] for a in h.aim], 1)
    rx = integrate(h.length, h.segments, shift)
    # Divide by sqrt(segments) so segmentation does not create energy.
    return x, tx, rx / np.sqrt(h.segments)


def forward(h, j, a, x, z, delay, v):
    grid, tx, rx = horizontal(h, j)
    kern = bank(h, v)[0][j]
    rig = Rig("opposed", 80)
    out = np.zeros((*a.shape, 2, len(z)), np.complex64)
    for t, pos in enumerate([-0.04, 0.04]):
        path = paths(rig, D, a, z, pos, delay)
        amp = np.exp(-K * 455000 * path) * np.interp(x, grid, tx[:, t])[..., None]
        for m in range(2):
            out[..., m, :] += amp * interp(kern[m, t], path)
    out *= direct(rig, BANDS[j], a, z)[..., None, :]
    weights = np.stack([np.interp(x, grid, b) for b in rx.T], -1)
    return out[..., None, :, :] * weights[..., None, None]


def sample(h, seed, cases):
    xyz, amp, truth, *_ = bed(torch.tensor([40.0]), seed, 0.15)
    xyz = xyz.numpy().astype(float)
    amp = amp.numpy()
    amp = amp[..., 0] + 1j * amp[..., 1]
    rng = np.random.default_rng(seed + 50000)
    radius = np.linalg.norm(xyz[:, :-1], axis=-1)
    angle = np.arcsin(xyz[:, :-1, 2] / radius)
    point = xyz[:, -1]
    offset = rng.uniform(-1, 1, (128, 1)) * C / 300000
    z = layout(h.rows) + rng.normal(0, 0.0001, h.rows)
    skew = rng.normal(0, np.deg2rad(3), (128, h.segments, 1, h.rows))
    gain = 10 ** (rng.normal(0, 0.6, (h.segments, 1, h.rows)) / 20)
    timing = rng.normal(0, 100e-9, (h.segments, 1, h.rows))
    coupling = 10 ** (-28 / 20) * np.exp(
        1j * rng.normal(0, np.pi, (h.segments, 1, h.rows))
    )
    bands = []
    for j, f in enumerate(BANDS):
        bottom = forward(
            h, j, angle, xyz[:, :-1, 0], z, (2 * (radius - D) + offset)[..., None], 0
        )
        data = [(bottom * amp[:, :-1, None, None, None]).sum(1)]
        for x, v in cases:
            upper = forward(
                h,
                j,
                np.arcsin(point[:, 2] / D),
                np.broadcast_to(x, (128,)),
                z,
                offset,
                v,
            )
            data.append(upper * amp[:, -1, None, None, None])
        y = np.stack(data) * 0.25
        raw = y.copy()
        y[..., 1:] += coupling[..., 1:] * raw[..., :-1]
        y[..., :-1] += coupling[..., :-1] * raw[..., 1:]
        y *= gain * np.exp(1j * (skew + 2 * np.pi * (f - 455000) * timing))
        bands.append(y.reshape(len(data), 128, h.segments, -1))
    signals = np.stack(bands, 2)
    shape = signals[0].shape
    noise = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * np.sqrt(SIG / 2)
    signals[0] += noise
    signals[1:] += signals[:1]
    return signals.astype("complex64"), truth.numpy().ravel()


def tensor(c):
    return torch.tensor(c, device=DEVICE, dtype=torch.float32)


def correlate(x, templates):
    # Per-band complex dot products, packed for Metal.
    y = np.concatenate([x.real, x.imag], -1)
    m = np.concatenate(
        [
            np.concatenate([templates.real, templates.imag], -1),
            np.concatenate([-templates.imag, templates.real], -1),
        ],
        1,
    )
    out = (tensor(y) @ tensor(m).transpose(1, 2)).cpu().numpy()
    re, im = np.split(out, 2, -1)
    return re + 1j * im


def normal(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def search(h, data, beams=BEAMS, speeds=SPEEDS, gap=0, penalty=0.006):
    z = layout(h.rows)
    size = len(ANGLES)
    # The bed has an unknown complex coefficient in each band and segment.
    a = normal(
        np.stack(
            [
                forward(h, j, ANGLES, np.zeros(size), z, 0, 0)[:, 0].reshape(size, -1)
                for j in range(5)
            ]
        )
    ).astype("complex64")
    y = data.transpose(1, 0, 2, 3)
    score = correlate(y.reshape(5, -1, 2 * h.rows), a).reshape(
        5, len(data), h.segments, size
    )
    idx = (abs(score) ** 2).sum((0, 2)).argmax(-1)
    level = score[:, np.arange(len(data)), :, idx].transpose(1, 0, 2)
    residual = y - level[..., None] * a[:, idx, None, :]
    raw = residual.reshape(5, len(data), -1)
    # Project candidate point through the same removal of the fitted bed.
    best = np.full(len(data), -np.inf)
    which = np.zeros((len(data), 3))
    for speed in speeds:
        for x in beams:
            p = np.stack(
                [
                    forward(h, j, ANGLES, np.full(size, x), z, 0, speed).reshape(
                        size, -1
                    )
                    for j in range(5)
                ]
            )
            p = p.astype("complex64")
            dots = correlate(raw, p)
            g = p.reshape(5, size, h.segments, -1).transpose(0, 2, 1, 3)
            gram = correlate(g.reshape(5, -1, 2 * h.rows), a).reshape(
                5, h.segments, size, size
            )
            norm = (abs(p) ** 2).sum((0, 2))[None, :] - (abs(gram) ** 2).sum((0, 1))[
                :, idx
            ].T
            vals = np.zeros((len(data), size))
            for k in (-1, 0, 1):
                phase = np.exp(2j * np.pi * np.arange(-2, 3) * k / 15)
                power = abs((dots * phase[:, None, None]).sum(0)) ** 2
                vals = np.maximum(vals, power / np.maximum(norm, 1e-6) / SIG)
            vals[
                (np.sin(ANGLES[idx, None]) - np.sin(ANGLES)[None, :]) * D <= gap
            ] = -np.inf
            top = vals.argmax(1)
            peak = vals[np.arange(len(data)), top]
            win = peak > best
            which[win] = np.stack(
                [ANGLES[top[win]], np.full(win.sum(), x), np.full(win.sum(), speed)], 1
            )
            best[win] = peak[win]
    # Channel errors scale with fitted bed strength.
    energy = (abs(level) ** 2).sum((0, 2)) / SIG
    return np.column_stack([ANGLES[idx], which, best - penalty * energy])


def run(h, seeds, cases, cal=512, variants=False, *, gap=0, penalty=0.006, grid=SPEEDS):
    pairs = [sample(h, i, cases) for i in seeds]
    data = np.concatenate([a for a, b in pairs], axis=1)
    truth = np.concatenate([b for a, b in pairs])
    configs = [("blind", BEAMS, grid)]
    if variants:
        configs += [("fixed", [0], [0]), ("lateral", BEAMS, [0])]
    for tag, beams, speeds in configs:
        pred = np.concatenate(
            [
                search(h, chunk, beams, speeds, gap, penalty)
                for chunk in np.array_split(
                    data.reshape(-1, 5, h.segments, h.rows * 2),
                    max(1, data.shape[0] * data.shape[1] // 1024),
                )
            ]
        ).reshape(len(data), -1, 5)
        cut = np.quantile(pred[0, :cal, 4], 0.99)
        false = 100 * (pred[0, cal:, 4] > cut).mean()
        for (x, v), est in zip(cases, pred[1:, cal:]):
            deep, upper, lateral, speed, best = est.T
            ok = (abs(40 * (np.sin(deep) - np.sin(truth[cal:]))) <= 0.2) & (
                abs(40 * (np.sin(upper) - np.sin(truth[cal:])) + 1) <= 0.2
            )
            good = ok & (best > cut)
            yield {
                "head": h.label,
                "decoder": tag,
                "x": x,
                "speed": v,
                "mj": bank(h, 0)[1],
                "n": len(best),
                "threshold": cut,
                "false": false,
                "possible": 100 * ok.mean(),
                "both": 100 * good.mean(),
                "beam_mae": np.mean(abs(lateral - x)),
                "speed_mae": np.mean(abs(speed - v)),
            }


if __name__ == "__main__":
    rows = []
    for name, s, n in [("B", 2, 8), ("B", 4, 8), ("B", 4, 12), ("A", 2, 12)]:
        for aim in [(0.0, 0.0), (-0.2, 0.2)]:
            h = Head(name, s, n, aim)
            rows.extend(
                run(
                    h,
                    range(66000, 66004),
                    [(0.18, 0), (-0.18, 0.45), (0.18, -0.45)],
                    256,
                    penalty=0,
                )
            )
            print(
                h.label,
                [
                    (round(r["both"], 1), round(r["possible"], 1), r["false"])
                    for r in rows[-3:]
                ],
            )
            write("results/pursuit_screen.csv", rows)
