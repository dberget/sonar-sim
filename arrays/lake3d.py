"""Single-ping, range-gated 3-D sonar simulator. SI units, positive z down."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

C = 1500.0
F = 455000.0
K = 2 * math.pi * F / C
TILT = math.radians(25)
RANGES = (5, 10, 20, 25, 40)
# roll residual (deg), phase residual (deg), clutter RMS relative to target, speed
CASES = {
    "clean": (0, 0, 0, 0),
    "drift": (0.1, 3, 0, 1.5),
    "clutter": (0.1, 3, 0.35, 1.5),
    "fast": (0.25, 8, 0.6, 3.576),
}


def layouts():
    sparse = json.loads(Path(__file__).with_name("arrays.json").read_text())
    for segments, rows in [(1, 2), (1, 4), (1, 6), (2, 4), (3, 4), (2, 6)]:
        name = "ref" if rows == 2 else "A" if segments == 1 else "B"
        choices = {"dense": np.arange(rows) * C / F * 500}
        if rows > 2:
            choices["uniform"] = np.linspace(0, 18 if rows == 4 else 40, rows)
            choices.update({k: v for k, v in sparse.items() if k.startswith(str(rows))})
        for label, z in choices.items():
            yield (
                f"{name}{segments}x{rows}_{label}",
                segments,
                (np.array(z) - np.mean(z)) / 1000,
            )


# Last axis holds real and imaginary parts, including on Metal.
def phasor(a):
    return torch.stack((torch.cos(a), torch.sin(a)), -1)


def mul(a, b):
    x, y = a.unbind(-1)
    u, v = b.unbind(-1)
    return torch.stack((x * u - y * v, x * v + y * u), -1)


def bar(r, x, length, segments, samples=96, k=K):
    """Integrate one-way spherical phase relative to aperture center."""
    s = (torch.arange(samples, device=r.device) + 0.5) * length / samples - length / 2
    d = s * (s - 2 * x[..., None])
    # Rationalized distance difference avoids subtracting almost equal ranges.
    delta = d / (torch.sqrt(r[..., None] ** 2 + d) + r[..., None])
    return phasor(-k * delta).unflatten(-2, (segments, samples // segments)).mean(-2)


def vertical(r, v, z):
    d = z * (z - 2 * r[..., None] * v[..., None])
    delta = d / (torch.sqrt(r[..., None] ** 2 + d) + r[..., None])
    return phasor(-K * delta)


def echoes(xyz, amp, gate, z, segments, speed, length=0.24):
    """Sum coherent point returns. xyz [ping, point, 3], amp [ping, point, IQ].
    gate is the reference one-way range. Positions are relative to the ping
    midpoint. RX channels are indexed by along-track segment then vertical row.
    """
    x, y, depth = xyz.unbind(-1)
    shift = speed * gate / C
    rt = ((x + shift) ** 2 + y * y + depth * depth).sqrt()
    rr = ((x - shift) ** 2 + y * y + depth * depth).sqrt()
    path = (rt - gate) + (rr - gate)
    weight = torch.sinc(path * 60000 / C) * 400 / (rt * rr)
    source = mul(amp, phasor(-K * path)) * weight[..., None]
    tx = bar(rt, x + shift, 0.10, 1).squeeze(-2)
    rx = bar(rr, x - shift, length, segments)
    v = (depth * math.cos(TILT) - y * math.sin(TILT)) / rr
    along = mul(mul(source, tx).unsqueeze(-2), rx)
    return mul(along.unsqueeze(-2), vertical(rr, v, z).unsqueeze(-3)).sum(1)


def estimate(iq, r, z, segments, speed, length=0.24):
    """Focus on the mid-ping broadside plane, then scan depression angles."""
    rx = bar(r, -speed * r / C, length, segments)
    focused = mul(iq, (rx * rx.new_tensor([1, -1]))[:, None, :, None]).sum(-3)
    angles = torch.linspace(2, 60, 2901, device=r.device).deg2rad()
    a = vertical(r[:, None], torch.sin(angles[None, :] - TILT), z)
    # Complex matched filter via two real batched matrix products.
    i, q = focused.unbind(-1)
    u, v = (t.transpose(1, 2) for t in a.unbind(-1))
    power = (i @ u + q @ v).square() + (q @ u - i @ v).square()
    # Fraction of focused row energy explained by a single direction.
    coherence = power.amax(-1) / (len(z) * focused.square().sum((-1, -2))).clamp_min(
        1e-20
    )
    return angles[power.argmax(-1)], coherence


def scene(n, seed, r, case):
    roll, phase, clutter, speed = CASES[case]
    rng = np.random.default_rng(seed)

    def draw(shape):
        return r.new_tensor(rng.standard_normal(shape))

    shape = (len(r), n)
    angle = r.new_tensor(rng.uniform(6, 48, shape)).deg2rad()
    residual = draw(shape) * math.radians(roll)
    # One dominant point and eight weaker, independently phased nearby returns.
    dims = (*shape, 9)
    offset = draw(dims)
    offset[..., 0] = 0
    theta = angle[..., None] + residual[..., None] + offset * 0.09
    x = draw(dims) * r[:, None, None] * 0.005
    x[..., 0] = 0
    distance = r[:, None, None] + draw(dims) * 0.005
    distance[..., 0] = r[:, None]
    yz = (distance**2 - x * x).sqrt()
    xyz = torch.stack((x, yz * theta.cos(), yz * theta.sin()), -1)
    amp = phasor(draw(dims) * 10) * clutter / math.sqrt(8)
    amp[..., 0, :] = r.new_tensor([1, 0])
    # Fixed per-channel SNR of 25 dB at 20 m before aperture losses.
    noise = draw((*shape, 12, 2)) * 10 ** (-25 / 20) / math.sqrt(2)
    skew = phasor(draw((*shape, 12)) * math.radians(phase))
    return xyz.flatten(0, 1), amp.flatten(0, 1), angle, noise, skew, speed


def benchmark(data, r, z, segments, length=0.24, quality=False):
    xyz, amp, angle, noise, skew, speed = data
    n = angle.size(1)
    gate = r.repeat_interleave(n)[:, None]
    iq = echoes(xyz, amp, gate, z, segments, speed, length).reshape(len(r), n, -1, 2)
    count = iq.size(2)
    iq = mul(iq, skew[:, :, :count]) + noise[:, :, :count] * math.sqrt(segments)
    guess, coherence = estimate(
        iq.unflatten(2, (segments, len(z))), r, z, segments, speed, length
    )
    error = ((guess.sin() - angle.sin()) * r[:, None] * 100).cpu().numpy()
    return (error, coherence.cpu().numpy()) if quality else error


def profile(r, segments, speed, length=0.24):
    """Two-way point response vs along-track displacement at fixed slant range."""
    x = torch.linspace(-0.8, 0.8, 3201, device=r.device)[None, :]
    rr = r[:, None]
    shift = speed * rr / C
    tx = bar(rr, x + shift, 0.10, 1).squeeze(-2)
    rx = bar(rr, x - shift, length, segments)
    w = bar(rr, -shift, length, segments) * r.new_tensor([1, -1])
    w = w / w.square().sum((-1, -2), keepdim=True).sqrt()
    out = mul(tx, mul(rx, w).sum(-2))
    return out.square().sum(-1).cpu().numpy()


def widths(p):
    mid = len(p) // 2
    mask = p >= p[mid] / 2
    if not mask[:mid].all() and not mask[mid:].all():
        left = np.flatnonzero(~mask[:mid])[-1]
        right = mid + np.flatnonzero(~mask[mid:])[0]
        return round((right - left - 1) * 0.05, 3)
    return float("nan")


def run(device, n, seed, out):
    start = time.monotonic()
    r = torch.tensor(RANGES, device=device, dtype=torch.float32)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "profiles.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "segments",
                "length_m",
                "speed_mps",
                "range_m",
                "width_cm",
                "center_vs_peak_db",
                "ping_step_cm",
            ]
        )
        for segments, length in [(s, l) for s in (1, 2, 3) for l in (0.24, 0.36, 0.48)]:
            for speed in (0, 1.5, 3.576):
                for distance, p in zip(RANGES, profile(r, segments, speed, length)):
                    writer.writerow(
                        [
                            segments,
                            length,
                            speed,
                            distance,
                            widths(p),
                            round(float(10 * np.log10(p[1600] / p.max())), 3),
                            round(200 * speed * distance / C, 2),
                        ]
                    )
    with (out / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "layout",
                "length_m",
                "rx_per_side",
                "range_m",
                "rmse_cm",
                "median_abs_cm",
                "p95_abs_cm",
                "within_20cm_pct",
                "over_1m_pct",
            ]
        )
        for case in CASES:
            data = scene(n, seed, r, case)
            for name, segments, positions in layouts():
                for length in (0.24, 0.36, 0.48) if name.endswith("-0.4") else (0.24,):
                    errors = benchmark(
                        data, r, r.new_tensor(positions), segments, length
                    )
                    if not np.isfinite(errors).all():
                        raise ValueError(name)
                    for distance, e in zip(RANGES, abs(errors)):
                        values = [
                            np.mean(e**2) ** 0.5,
                            *np.percentile(e, [50, 95]),
                            100 * np.mean(e <= 20),
                            100 * np.mean(e > 100),
                        ]
                        writer.writerow(
                            [
                                case,
                                name,
                                length,
                                segments * len(positions),
                                distance,
                                *[round(float(v), 4) for v in values],
                            ]
                        )
            f.flush()
            print(device, case, round(time.monotonic() - start, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.device, args.trials, args.seed, args.out)
