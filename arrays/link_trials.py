"""Fixed hardware per 128 cells. Paired target/empty controls share electronics noise."""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from aperture import (
    DESIGNS,
    coherent_predict,
    coherent_table,
    geometry,
    scene,
    summarize,
)
from chirp import lfm_gate, receive
from lake3d import TILT, C, F
from link import Array, Budget


def simulate(
    r,
    seed,
    design,
    z,
    bw,
    d,
    stress,
    budget=None,
    *,
    center=F,
    tilt=TILT,
    gate_function=lfm_gate,
    **point_args,
):
    s, length = DESIGNS[design]
    b = budget or (
        Budget(design, temp=5, ambient=45, efficiency=0.08, rvs_offset=-3, width=80000)
        if stress
        else Budget(design)
    )
    hw = Array(b, z, s, seed + 31000, [d], 128, bw)
    data = scene(r, seed, 0.15, **point_args)
    offset = (
        r.new_tensor(np.random.default_rng(seed + 40000).uniform(-1, 1, (128, 1, 1)))
        * C
        / (4 * bw)
    )

    def echo(x, n):
        return receive(
            x,
            r,
            hw.z,
            s,
            length,
            bw,
            5,
            seed,
            n,
            offset,
            hw,
            center,
            tilt,
            gate_function,
        )[0]

    xyz, amp, *rest = data
    bed = echo((xyz[:, :-1], amp[:, :-1], *rest), 0)
    point = (xyz[:, -1:], amp[:, -1:], *rest)
    target = echo(point, 0)
    noise = echo(point, 1) - target
    return bed, target, noise, data[2].flatten()


def run(args):
    start = time.monotonic()
    device = args.device
    r = torch.tensor([args.distance], device=device, dtype=torch.float32)
    z = geometry(12, args.span)
    lookup = coherent_table(args.distance, z, device, args.bw, True)
    with args.out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "design",
                "range_m",
                "span_mm",
                "bw_hz",
                "pulse_w",
                "ts_db",
                "case",
                "n",
                "bottom_pct",
                "pair_pct",
                "over1m_pct",
                "both_pct",
                "low95",
                "high95",
            ]
        )
        for name in DESIGNS:
            draws = [
                simulate(
                    r, seed, name, r.new_tensor(z), args.bw, args.distance, args.stress
                )
                for seed in range(args.seed, args.seed + args.batches)
            ]
            bed, point, noise, truth = (torch.cat(x) for x in zip(*draws))
            for power in args.watts:
                for ts in [None, *args.targets]:
                    ratio = 0 if ts is None else 10 ** ((ts + 55) / 20)
                    iq = (bed + point * ratio) * math.sqrt(power / 20) + noise
                    pred = torch.cat(
                        [coherent_predict(block, lookup, 1) for block in iq.split(128)]
                    )
                    metrics = summarize(
                        pred.cpu().numpy(),
                        truth.cpu().numpy(),
                        args.distance,
                        not args.no_guard,
                        ts is None,
                    )
                    w.writerow(
                        [
                            name,
                            args.distance,
                            args.span,
                            args.bw,
                            power,
                            ts,
                            "flat" if ts is None else "same",
                            len(truth),
                            *np.round(metrics, 4),
                        ]
                    )
                f.flush()
                print(name, power, round(time.monotonic() - start, 2), flush=True)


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
    p.add_argument("--no-guard", action="store_true")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--distance", type=int, default=40)
    p.add_argument("--span", type=int, default=160)
    p.add_argument("--bw", type=int, default=150000)
    p.add_argument("--seed", type=int, default=11200)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--watts", type=float, nargs="+", default=[5, 20, 40, 80, 160, 320])
    p.add_argument("--targets", type=float, nargs="+", default=[-45, -55, -65])
    p.add_argument("--out", type=Path, default=Path("results/link_40.csv"))
    run(p.parse_args())
