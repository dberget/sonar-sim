"""Coherent range-gate CHIRP and joint one/two-direction estimation."""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from bottom import bed
from lake3d import TILT, C, F, bar, benchmark, layouts, mul, phasor

RANGES = (10, 20, 25, 40)
DESIGNS = {
    "A": ("A1x6_6-0.4", 0.24),
    "B": ("B2x6_6-0.4", 0.36),
    "B3": ("B3x4_4-0.4", 0.48),
}
PULSE = 0.001


def bands(bw, count, r, center=F):
    return center + ((torch.arange(count, device=r.device) + 0.5) / count - 0.5) * bw


def compression(delay, bw, duration):
    """Normalized autocorrelation envelope of a rectangular linear FM pulse."""
    overlap = (1 - delay.abs() / duration).clamp_min(0)
    return overlap * torch.sinc(bw * delay * overlap)


def lfm_gate(delay, bw, count, index, center=F):
    """Matched integral over one disjoint time window of a continuous LFM.
    delay is relative to the requested range. Phase convention is received
    times conjugate reference, including the carrier. Window energy normalized.
    """
    width = PULSE / count
    start = -PULSE / 2 + index * width
    lo = (delay - PULSE / 2).clamp_min(start)
    hi = (delay + PULSE / 2).clamp_max(start + width)
    overlap = (hi - lo).clamp_min(0)
    slope = bw / PULSE
    scale = overlap / width * torch.sinc(slope * delay * overlap)
    phase = -2 * math.pi * delay * (center + slope * (hi + lo - delay) / 2)
    return phasor(phase) * scale[..., None]


def receive(
    data,
    r,
    z,
    s,
    length,
    bw,
    count,
    seed,
    noise_scale=1.0,
    gate_offset=0.0,
    hardware=None,
    center=F,
    tilt=TILT,
    gate_function=lfm_gate,
):
    xyz, amp, angle, noise, skew, speed = data
    n = angle.shape[1]
    gate = r.repeat_interleave(n)[:, None]
    x, y, h = xyz.unbind(-1)
    shift = speed * gate / C
    rt = ((x + shift) ** 2 + y * y + h * h).sqrt()
    rr = ((x - shift) ** 2 + y * y + h * h).sqrt()
    v = (h * math.cos(tilt) - y * math.sin(tilt)) / rr
    d = z * (z - 2 * rr[..., None] * v[..., None])
    path = ((rt - gate) + (rr - gate))[..., None] + d / (
        (rr[..., None] ** 2 + d).sqrt() + rr[..., None]
    )
    path = path - 2 * gate_offset
    spread = 400 / (rt * rr)
    # Equal total energy: each subpulse gets 1/count of the power integral.
    # Couple the mean noise to the single-band trial, with independent residuals.
    rng = np.random.default_rng(seed + 9000)
    residual = (
        r.new_tensor(rng.normal(size=(count, *noise.shape)))
        * 10 ** (-25 / 20)
        / math.sqrt(2)
    )
    noises = noise + math.sqrt(count) * (residual - residual.mean(0))
    out = []
    for j, f in enumerate(bands(bw, count, r, center).unbind()):
        k = 2 * math.pi * f / C
        tx = bar(rt, x + shift, 0.1, 1, k=k).squeeze(-2)
        rx = bar(rr, x - shift, length, s, k=k)
        along = mul(mul(amp, tx).unsqueeze(-2), rx)
        wave = gate_function(path / C, bw, count, j, center) * spread[..., None, None]
        if hardware is not None:
            wave = hardware.filter_points(wave, v, j, f)
        iq = (
            mul(along.unsqueeze(-2), wave.unsqueeze(-3))
            .sum(1)
            .reshape(len(r), n, -1, 2)
        )
        if hardware is not None:
            iq = hardware.channels(iq, j)
        iq = mul(iq, skew[:, :, : s * len(z)]) + noises[j, :, :, : s * len(z)] * (
            math.sqrt(s) * noise_scale
        )
        w = bar(r, -speed * r / C, length, s, k=k) * r.new_tensor([1, -1])
        w = w / w.square().sum((-1, -2), keepdim=True).sqrt()
        out.append(mul(iq.unflatten(2, (s, len(z))), w[:, None, :, None]).sum(-3))
    # Unit-norm focusing preserves channel noise variance, which scales with
    # segment count. Whiten to the common reference before model selection.
    return torch.stack(out, 2) / math.sqrt(s)


def dictionary(r, z, bw, count, step=0.25):
    """Pack complex subspace projectors for all steering pairs as real columns."""
    angles = np.arange(2, 60.0001, step)
    v = np.sin(np.deg2rad(angles) - TILT)
    delta = np.sqrt(r * r + z**2 - 2 * r * v[:, None] * z) - r
    f = F + ((np.arange(count) + 0.5) / count - 0.5) * bw
    a = np.exp(-2j * np.pi * f[:, None, None] * delta / C) / np.sqrt(len(z))
    i, j = np.triu_indices(len(angles), k=1)
    u = a[:, i]
    b = a[:, j]
    b -= u * (u.conj() * b).sum(-1, keepdims=True)
    b /= np.linalg.norm(b, axis=-1, keepdims=True)

    def projector(x):
        return x[..., None] * x[..., None, :].conj()

    single = projector(a)
    pair = single[:, i] + projector(b)
    # Pack each Hermitian matrix as its diagonal and scaled upper triangle.
    # The real dot product then gives trace(P yy*).
    p, q = np.triu_indices(len(z), 1)
    all_p = np.concatenate([single, pair], axis=1)
    upper = all_p[..., p, q]
    packed = np.concatenate(
        [all_p.diagonal(axis1=-2, axis2=-1).real, 2 * upper.real, 2 * upper.imag], -1
    )
    return (
        packed.transpose(0, 2, 1).reshape(-1, packed.shape[1]).astype("f"),
        angles,
        i,
        j,
    )


def features(iq):
    rows = iq.size(-2)
    p, q = torch.triu_indices(rows, rows, 1, device=iq.device)
    prod = mul(iq[..., p, :], iq[..., q, :] * iq.new_tensor([1, -1]))
    return torch.cat([iq.square().sum(-1), prod[..., 0], prod[..., 1]], -1).flatten(-2)


def solve(iq, table, count):
    """Compare best one- and two-angle least squares fits without truth labels."""
    mat, angles, lo, hi = table
    score = features(iq) @ mat
    single, idx = score[:, : len(angles)].max(1)
    pair, idx2 = score[:, len(angles) :].max(1)
    total = iq.square().sum((1, 2, 3)).clamp_min(1e-12)
    # Require a gain above the noise floor as well as channel calibration leakage.
    penalty = (count + 6 * math.sqrt(count)) * count * 10 ** (-25 / 10) + 0.015 * total
    use = pair - single > penalty
    one = angles[idx]
    two = torch.where(use, angles[hi[idx2]], one)
    other = torch.where(use, angles[lo[idx2]], torch.zeros_like(one))
    return torch.stack(
        [
            one,
            single / total,
            two,
            torch.maximum(single, pair - penalty) / total,
            other,
        ],
        1,
    )


def scenes(r, seed, case):
    data = bed(r, seed, 0 if case == "flat" else 0.15)
    xyz, amp, angles, *rest = data
    h = angles.sin() * r[:, None] - 1
    if case in ("mixed", "extended"):
        rng = np.random.default_rng(seed + 7000)
        offset = r.new_tensor(rng.uniform(-0.006, 0.006, angles.shape))
        radius = r[:, None] + offset
        h = (
            angles.sin() * r[:, None]
            - r.new_tensor(rng.uniform(0.4, 1.35, angles.shape))
        ).clamp_min(0.2)
        # Preserve the original residual roll rotation of this realization.
        old = torch.atan2(xyz[:, -1, 2], xyz[:, -1, 1])
        residual = old - ((angles.sin() * r[:, None] - 1) / r[:, None]).asin().flatten()
        a = (h / radius).asin().flatten() + residual
        xyz[:, -1, 1] = radius.flatten() * a.cos()
        xyz[:, -1, 2] = radius.flatten() * a.sin()
        amp[:, -1] *= r.new_tensor(rng.uniform(0.5, 1.5, (len(xyz), 1)))
    if case == "extended":
        # Add two more cells on either side at the original scatterer density.
        xyzs, amps = [], []
        for index in (-2, -1, 1, 2):
            rr = (
                r[:, None, None]
                + r.new_tensor(rng.uniform(-0.0125, 0.0125, (*angles.shape, 64)))
                + index * 0.025
            )
            x = rr * r.new_tensor(rng.uniform(-0.018, 0.018, rr.shape))
            depth = (r[:, None] * angles.sin())[..., None].expand_as(x)
            y = (rr.square() - depth.square() - x.square()).sqrt()
            rot = residual.reshape(*angles.shape, 1)
            xyzs.append(
                torch.stack(
                    (
                        x,
                        y * rot.cos() - depth * rot.sin(),
                        y * rot.sin() + depth * rot.cos(),
                    ),
                    -1,
                ).flatten(0, 1)
            )
            amps.append(
                phasor(r.new_tensor(rng.uniform(-math.pi, math.pi, rr.shape))).flatten(
                    0, 1
                )
                / 8
            )
        data = (torch.cat([xyz, *xyzs], 1), torch.cat([amp, *amps], 1), angles, *rest)
    return data, h


def collect(r, seeds, cases, name, settings, guard=False):
    start = time.monotonic()
    layout, length = DESIGNS[name]
    s, z = next((s, z) for key, s, z in layouts() if key == layout)
    positions = r.new_tensor(z)
    records = {}
    for case in cases:
        batch, heights = zip(*(scenes(r, seed, case) for seed in seeds))
        height = torch.cat(heights, 1)
        truth = torch.cat([data[2] for data in batch], 1)
        legacy = [
            benchmark(data, r, positions, s, length, quality=True) for data in batch
        ]
        err, q = (np.concatenate(x, axis=1) for x in zip(*legacy))
        records[case, "legacy"] = (
            err,
            q,
            np.zeros_like(err),
            np.full_like(err, np.inf),
        )
        for bw, count in settings:
            full = torch.cat(
                [
                    receive(data, r, positions, s, length, bw, count, seed)
                    for data, seed in zip(batch, seeds)
                ],
                1,
            )
            for nb, iq in [(1, full.mean(2, keepdim=True)), (count, full)]:
                pred = []
                for d, samples in zip(RANGES, iq):
                    mat, angles, i, j = dictionary(d, z, bw, nb)
                    table = (
                        r.new_tensor(mat),
                        r.new_tensor(np.deg2rad(angles)),
                        torch.as_tensor(i, device=r.device),
                        torch.as_tensor(j, device=r.device),
                    )
                    pred.append(
                        torch.cat(
                            [solve(part, table, nb) for part in samples.split(128)]
                        )
                    )
                a, c, b, q, other = torch.stack(pred).unbind(-1)
                estimates = [
                    ("one", a, c, torch.zeros_like(a)),
                    ("joint", b, q, other),
                ]
                if guard:
                    # Large depth changes from a second direction can be aliases.
                    agree = (r[:, None] * (a.sin() - b.sin())).abs() <= 0.35
                    estimates.append(
                        (
                            "guard",
                            torch.where(agree, b, a),
                            torch.where(agree, q, c),
                            torch.where(agree, other, torch.zeros_like(other)),
                        )
                    )
                for label, guess, quality, second in estimates:
                    err = (guess.sin() - truth.sin()) * r[:, None] * 100
                    records[case, f"{bw // 1000}k-{nb}-{label}"] = tuple(
                        v.cpu().numpy()
                        for v in (
                            err,
                            quality,
                            second,
                            100 * (second.sin() * r[:, None] - height),
                        )
                    )
        print(name, case, round(time.monotonic() - start, 1), flush=True)
    return records


def report(writer, name, results):
    for (case, method), (errors, quality, other, upper) in results.items():
        for d, e, q, second, miss in zip(
            RANGES, abs(errors), quality, other, abs(upper)
        ):
            for keep in ("all", "90%", "gate"):
                mask = np.ones(len(e), bool)
                if keep == "90%":
                    mask[np.argsort(q)[: len(e) - round(0.9 * len(e))]] = False
                elif keep == "gate":
                    mask = q >= 0.85
                good = (e <= 20) & mask
                base = abs(results[case, "legacy"][0][RANGES.index(d)]) <= 20
                delta = good.astype(float) - base.astype(float)
                vals = [
                    100 * mask.mean(),
                    100 * good.mean(),
                    100 * ((e > 100) & mask).mean(),
                    100 * (second > 0).mean(),
                    100 * (good & (second > 0) & (miss <= 20)).mean()
                    if case != "flat"
                    else np.nan,
                    100 * delta.mean(),
                    196 * delta.std() / math.sqrt(len(e)),
                ]
                if mask.any():
                    vals.extend(
                        [
                            np.mean(e[mask] ** 2) ** 0.5,
                            *np.percentile(e[mask], [50, 95]),
                        ]
                    )
                else:
                    vals.extend([np.nan] * 3)
                writer.writerow(
                    [name, case, method, d, keep, len(e), *np.round(vals, 4)]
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
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("results/chirp.csv"))
    p.add_argument("--designs", nargs="+", default=list(DESIGNS))
    p.add_argument("--seed", type=int, default=800)
    p.add_argument(
        "--cases",
        nargs="+",
        choices=["flat", "same", "mixed", "extended"],
        default=["flat", "same", "mixed"],
    )
    p.add_argument("--guard", action="store_true")
    args = p.parse_args()
    r = torch.tensor(RANGES, device=args.device, dtype=torch.float32)
    with args.out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "design",
                "case",
                "method",
                "range_m",
                "keep",
                "n",
                "retained_pct",
                "success_pct",
                "over_1m_pct",
                "pair_pct",
                "both_pct",
                "delta_all_pp",
                "half95_pp",
                "rmse_cm",
                "median_cm",
                "p95_cm",
            ]
        )
        for name in args.designs:
            results = collect(
                r,
                range(args.seed, args.seed + args.batches),
                args.cases,
                name,
                [(60000, 5), (150000, 5)],
                args.guard,
            )
            report(w, name, results)
            f.flush()
