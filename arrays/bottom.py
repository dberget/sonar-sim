"""Held-out distributed lakebed range cells, with optional competing return."""

import csv
import math
from pathlib import Path

import numpy as np
import torch

from lake3d import benchmark, layouts, phasor


def bed(r, seed, competitor, n=128, *, height=1, lateral=0):
    rng = np.random.default_rng(seed)
    shape = (len(r), n)
    dims = (*shape, 64)

    def normal(size):
        return r.new_tensor(rng.standard_normal(size))

    # Horizontal bottom through the nominal crossing. Random phases approximate
    # unresolved roughness. Sample the compressed range cell and along-track fan.
    angle = r.new_tensor(rng.uniform(8, 35, shape)).deg2rad()
    depth = r[:, None, None] * angle[..., None].sin()
    radius = r[:, None, None] + r.new_tensor(rng.uniform(-0.0125, 0.0125, dims))
    x = radius * r.new_tensor(rng.uniform(-0.018, 0.018, dims))
    y = (radius.square() - depth.square() - x.square()).sqrt()
    xyz = torch.stack([x, y, depth.expand_as(x)], -1)
    amp = phasor(normal(dims) * 10) / math.sqrt(64)
    # Same slant range, one metre above bottom. Relative to unfiltered bed RMS.
    h = (depth - height).clamp_min(0.15)
    point = torch.cat(
        [
            torch.zeros_like(h) + lateral,
            (r[:, None, None] ** 2 - h * h - lateral**2).sqrt(),
            h,
        ],
        -1,
    )
    xyz = torch.cat([xyz, point.unsqueeze(-2)], -2)
    amp = torch.cat([amp, phasor(normal((*shape, 1)) * 10) * competitor], -2)
    roll = normal((*shape, 1)) * math.radians(0.1)
    y, z = xyz[..., 1].clone(), xyz[..., 2].clone()
    xyz[..., 1] = y * roll.cos() - z * roll.sin()
    xyz[..., 2] = y * roll.sin() + z * roll.cos()
    noise = normal((*shape, 12, 2)) * 10 ** (-25 / 20) / math.sqrt(2)
    skew = phasor(normal((*shape, 12)) * math.radians(3))
    return xyz.flatten(0, 1), amp.flatten(0, 1), angle, noise, skew, 1.5


def run(device, out):
    r = torch.tensor([10.0, 20.0, 25.0, 40.0], device=device)
    selected = [
        (name, s, r.new_tensor(z), length)
        for name, s, z in layouts()
        if name.endswith("-0.4") or name == "A1x6_dense"
        for length in ([0.24, 0.36, 0.48] if name.endswith("-0.4") else [0.24])
    ]
    out.mkdir(exist_ok=True, parents=True)
    with (out / "bottom.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "competitor",
                "layout",
                "length_m",
                "range_m",
                "min_coherence",
                "kept_pct",
                "rmse_cm",
                "median_abs_cm",
                "p95_abs_cm",
                "within_20cm_pct",
                "over_1m_pct",
            ]
        )
        for level in (0, 0.15):
            results = [[] for _ in selected]
            for seed in range(800, 808):
                data = bed(r, seed, level)
                for (_, s, z, length), errors in zip(selected, results):
                    errors.append(benchmark(data, r, z, s, length, quality=True))
            for (name, _, _, length), errors in zip(selected, results):
                for distance, all_errors, q in zip(
                    r.tolist(), *(np.concatenate(a, axis=1) for a in zip(*errors))
                ):
                    for threshold in (0, 0.7, 0.85, 0.95):
                        e = abs(all_errors[q >= threshold])
                        if not len(e):
                            continue
                        stats = [
                            np.mean(e**2) ** 0.5,
                            *np.percentile(e, [50, 95]),
                            100 * np.mean(e <= 20),
                            100 * np.mean(e > 100),
                        ]
                        writer.writerow(
                            [
                                level,
                                name,
                                length,
                                distance,
                                threshold,
                                round(100 * len(e) / len(q), 3),
                                *np.round(stats, 4),
                            ]
                        )
            f.flush()
            print(device, level, flush=True)


if __name__ == "__main__":
    run(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
        Path("results"),
    )
