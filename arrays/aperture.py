"""Compare sparse vertical arrays under matched CHIRP scenes and noise."""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from bottom import bed
from chirp import features, receive
from lake3d import TILT, C, F, layouts

BW = 150000
BANDS = 5
DISTANCES = (25, 40)
DESIGNS = {"A": (1, 0.24), "B": (2, 0.36)}
SPANS = (40.5, 65, 90, 120, 160, 200)


def geometry(rows, mm):
    if mm == 0:
        return (np.arange(rows) - (rows - 1) / 2) * C / (2 * F)
    if rows == 6 and mm == 40.5:
        return next(z for name, _, z in layouts() if name == "A1x6_6-0.4")
    # Select by array response only, without simulated target labels.
    rng = np.random.default_rng(1000 * rows + round(10 * mm))
    u = np.linspace(0, 1, rows)
    draws = u + rng.uniform(-0.45, 0.45, (256, rows)) / (rows - 1)
    draws[:, 0] = 0
    draws[:, -1] = 1
    candidates = np.round(draws * mm * 4) / 4000
    candidates = candidates[np.diff(candidates, axis=1).min(1) >= 0.0015]
    du = np.linspace(C / F / (mm * 0.001), 0.90, 400)
    power = 0
    for f in F + np.arange(-2, 3) * (BW / BANDS):
        phase = (2 * np.pi * f / C) * candidates[:, :, None] * du
        power = power + np.abs(np.exp(1j * phase).mean(1)) ** 2
    z = candidates[power.max(1).argmin()]
    return z - z.mean()


def table(distance, z, device, bw=BW):
    # Gram-Schmidt steering pairs, packed directly to limit temporary storage.
    angles = np.deg2rad(np.arange(2, 60.001, 0.25))
    i, j = np.triu_indices(len(angles), 1)
    delta = (
        np.sqrt(distance**2 + z * z - 2 * distance * np.sin(angles[:, None] - TILT) * z)
        - distance
    )
    p, q = np.triu_indices(len(z), 1)
    dest = np.empty((BANDS, len(z) ** 2, len(angles) + len(i)), np.float32)
    for k, f in enumerate(F + np.arange(-2, 3) * (bw / BANDS)):
        a = (np.exp(-2j * np.pi * f / C * delta) / np.sqrt(len(z))).astype("complex64")
        b = a[j]
        b -= a[i] * (a[i].conj() * b).sum(1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)

        def pack(t):
            upper = t[:, p] * t[:, q].conj()
            return np.concatenate([abs(t) ** 2, 2 * upper.real, 2 * upper.imag], axis=1)

        single = pack(a)
        dest[k, :, : len(a)] = single.T
        dest[k, :, len(a) :] = (single[i] + pack(b)).T
    return tuple(
        torch.as_tensor(t, device=device)
        for t in (dest.reshape(-1, dest.shape[-1]), angles.astype("f"), i, j)
    )


def predict(iq, lookup, scale):
    mat, angles, i, j = lookup
    score = features(iq) @ mat
    best, idx = score[:, : len(angles)].max(1)
    pair, idx2 = score[:, len(angles) :].max(1)
    energy = iq.square().sum((1, 2, 3))
    noise = BANDS * 10 ** (-25 / 10) * scale**2
    threshold = (BANDS + 6 * math.sqrt(BANDS)) * noise + 0.015 * energy
    valid = pair - best > threshold
    return torch.stack(
        [angles[idx], angles[j[idx2]], angles[i[idx2]], valid.float()], 1
    )


def coherent_table(
    distance,
    z,
    device,
    bw=BW,
    delay_search=False,
    *,
    center=F,
    tilt=TILT,
    steering=None,
):
    """Fit a spectrally coherent upper point after projecting out each possible bed."""
    angles = np.deg2rad(np.arange(2, 60.001, 0.25))
    i, j = np.triu_indices(len(angles), 1)
    delta = (
        np.sqrt(distance**2 + z * z - 2 * distance * np.sin(angles[:, None] - tilt) * z)
        - distance
    )
    freq = center + np.arange(-2, 3) * (bw / BANDS)
    a = (
        np.exp(-2j * np.pi * freq[:, None, None] / C * delta) / np.sqrt(len(z))
    ).astype("complex64")
    if steering is not None:
        a = steering.astype("complex64")
        a /= np.linalg.norm(a, axis=2, keepdims=True)
    # Independent bed amplitude per band, common complex target amplitude.
    point = a[:, i]
    bed_vectors = a[:, j]
    point -= bed_vectors * (point * bed_vectors.conj()).sum(-1, keepdims=True)
    point /= np.sqrt((abs(point) ** 2).sum((0, 2), keepdims=True))

    def stacked(x):
        return np.concatenate([x.real, x.imag], -1).astype("f")

    # Unknown sub-cell offset expressed in round-trip delays. The unknown
    # complex amplitude absorbs the phase at the carrier.
    shifts = np.array([-1, 0, 1]) / (3 * bw) if delay_search else np.zeros(1)
    templates = []
    for shift in shifts:
        phase = np.exp(2j * np.pi * (freq - center) * shift).astype("complex64")
        t = (point * phase[:, None, None]).transpose(1, 0, 2).reshape(len(i), -1)
        templates.append(stacked(t).T.copy())
    return tuple(
        torch.as_tensor(x, device=device)
        for x in (
            stacked(a).transpose(0, 2, 1).copy(),
            np.stack(templates),
            angles.astype("f"),
            i,
            j,
        )
    )


def coherent_predict(iq, lookup, scale, *, diagnostics=False):
    a, t, angles, i, j = lookup
    x, y = iq.unbind(-1)

    def response(r, s, m):
        return (torch.cat([r, s], -1) @ m).square() + (
            torch.cat([s, -r], -1) @ m
        ).square()

    score = response(x.transpose(0, 1), y.transpose(0, 1), a).sum(0)
    residual = response(x.flatten(1), y.flatten(1), t[0])
    for template in t[1:].unbind():
        residual = torch.maximum(
            residual, response(x.flatten(1), y.flatten(1), template)
        )
    best, idx = score.max(1)
    pair, idx2 = (score[:, j] + residual).max(1)
    noise = BANDS * 10 ** (-25 / 10) * scale**2
    if diagnostics:
        return torch.stack(
            [
                angles[idx],
                angles[j[idx2]],
                angles[i[idx2]],
                (pair - best) / noise,
                iq.square().sum((1, 2, 3)) / noise,
                best / noise,
            ],
            1,
        )
    valid = pair - best > (9 + math.log(len(t))) * noise + 0.015 * iq.square().sum(
        (1, 2, 3)
    )
    return torch.stack(
        [angles[idx], angles[j[idx2]], angles[i[idx2]], valid.float()], 1
    )


def scene(r, seed, level, **point):
    # Preserve the original 12 noise/skew channels and append independent extras.
    xyz, amp, a, noise, skew, speed = bed(r, seed, level, **point)
    _, _, _, extra, phase, _ = bed(r, seed + 50000, level)
    return xyz, amp, a, torch.cat((noise, extra), 2), torch.cat((skew, phase), 2), speed


def summarize(pred, truth, d, guard, flat):
    one, deep, upper, valid = pred.T
    use = valid > 0
    if guard:
        use &= d * abs(np.sin(one) - np.sin(deep)) <= 0.35
    err = d * (np.sin(np.where(use, deep, one)) - np.sin(truth))
    top = d * (np.sin(upper) - np.sin(truth)) + 1
    both = use & (abs(err) <= 0.2) & (abs(top) <= 0.2)
    n = len(err)
    rate = both.mean()
    w = 1.96
    mid = (rate + w * w / (2 * n)) / (1 + w * w / n)
    delta = w * np.sqrt(rate * (1 - rate) / n + w * w / (4 * n * n)) / (1 + w * w / n)
    return [
        100 * x for x in ((abs(err) <= 0.2).mean(), use.mean(), (abs(err) > 1).mean())
    ] + (
        [np.nan] * 3 if flat else [100 * rate, 100 * (mid - delta), 100 * (mid + delta)]
    )


def run(args):
    start = time.monotonic()
    r = torch.tensor(DISTANCES, dtype=torch.float32, device=args.device)
    scenes = [
        (seed, level, scene(r, seed, level))
        for level in (0.15, 0.0)
        for seed in range(args.seed, args.seed + args.batches)
    ]
    offsets = {
        seed: r.new_tensor(
            np.random.default_rng(seed + 31000).uniform(-1, 1, (len(r) * 128, 1, 1))
        )
        * C
        / (4 * args.bw)
        if args.jitter
        else 0.0
        for seed, _, _ in scenes
    }
    n = 128 * args.batches
    truth = torch.cat([data[2] for _, _, data in scenes], 1).cpu().numpy()
    with args.out.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "design",
                "rows",
                "rx_side",
                "span_mm",
                "range_m",
                "gain_db",
                "method",
                "case",
                "n",
                "bottom_pct",
                "pair_pct",
                "over1m_pct",
                "both_pct",
                "low95",
                "high95",
                "positions_mm",
            ]
        )
        for rows in args.rows:
            for mm in args.spans:
                z = geometry(rows, mm)
                coords = " ".join(f"{v:.2f}" for v in (z - z.min()) * 1000)
                inputs = []
                for design, (s, length) in DESIGNS.items():

                    def simulate(scale, z=z, s=s, length=length):
                        iq = torch.cat(
                            [
                                receive(
                                    data,
                                    r,
                                    r.new_tensor(z),
                                    s,
                                    length,
                                    args.bw,
                                    BANDS,
                                    seed,
                                    scale,
                                    offsets[seed],
                                )
                                for seed, _, data in scenes
                            ],
                            1,
                        )
                        return iq

                    noisy = simulate(1)
                    if any(args.gain):
                        clean = simulate(0)
                    for gain in args.gain:
                        scale = 10 ** (-gain / 20)
                        iq = noisy if not gain else clean + scale * (noisy - clean)
                        inputs.append((design, s, gain, scale, iq))
                for k, d in enumerate(DISTANCES):
                    lookup = (
                        coherent_table(d, z, r.device, args.bw, args.delay_search)
                        if args.coherent
                        else table(d, z, r.device, args.bw)
                    )
                    solve = coherent_predict if args.coherent else predict
                    for design, s, gain, scale, iq in inputs:
                        pred = (
                            torch.cat(
                                [
                                    solve(block, lookup, scale)
                                    for block in iq[k].split(128)
                                ]
                            )
                            .cpu()
                            .numpy()
                        )
                        for guard in (True, False):
                            for flat, sl in [
                                (False, slice(0, n)),
                                (True, slice(n, None)),
                            ]:
                                stats = summarize(
                                    pred[sl], truth[k, sl], d, guard, flat
                                )
                                writer.writerow(
                                    [
                                        design,
                                        rows,
                                        rows * s,
                                        round(float(np.ptp(z) * 1000), 4),
                                        d,
                                        gain,
                                        "guard" if guard else "joint",
                                        "flat" if flat else "same",
                                        n,
                                        *np.round(stats, 4),
                                        coords,
                                    ]
                                )
                    del lookup
                f.flush()
                print(
                    args.device,
                    rows,
                    mm,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    p.add_argument("--bw", type=int, default=BW)
    p.add_argument("--delay-search", action="store_true")
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--coherent", action="store_true")
    p.add_argument("--rows", nargs="+", type=int, default=[6, 8, 10, 12])
    p.add_argument("--spans", nargs="+", type=float, default=SPANS)
    p.add_argument("--gain", nargs="+", type=float, default=[0])
    p.add_argument("--seed", type=int, default=4100)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("results/aperture.csv"))
    run(p.parse_args())
