"""Recheck selected designs against sampled, noisy channels and finite scan steps."""

import csv
import tempfile

import numpy as np

import elements468 as m
from sector468 import split
from spin468 import RPM, scene
from sweep468 import D, R, U, X, metrics, steering
from test_elements468 import target


def pairs(lib, arr, rpm, az):
    angles = 6 + np.rad2deg(X / R)
    drive = steering(arr, R, angles, 0, 0).conj()
    responses = []
    for i, x in enumerate([-D / 2, D / 2, 0]):
        t = 6 + np.rad2deg(x / R)
        sig = m.record(
            lib, arr, m.points(target(R, t, az), rpm), rpm, noise_seed=805 + i
        )
        rx = m.focus(lib, arr, sig, rpm, np.deg2rad(angles), np.array([R]), bands=True)[
            :, 0
        ]
        del sig
        tx = drive * steering(arr, R, t, az, 0)
        responses.append(
            [
                rx,
                rx * abs(tx.mean(1)) ** 2,
                rx
                * abs((tx * (1 - 0.8 * np.cos(2 * np.pi * U[:, None]))).mean(1)) ** 2
                / 1.32,
            ]
        )
    for label, k, start in [
        ("Broad", 0, 0),
        ("Focused", 1, 0),
        ("High two", 1, 3),
        ("High three + edge TX", 2, 2),
        ("High two + edge TX", 2, 3),
        ("1100 + edge TX", 2, 4),
    ]:
        p = np.array(responses)[:, k, :, start:].mean(2)
        pair = p[0] + p[1]
        dip, sep, spill = metrics(pair, p[2])

        # Worst midpoint-to-peak dip across displayed beam sample offsets.
        def coarse(phase, pair=pair):
            q = np.arange(-10, 11) * 0.15 + phase
            px = np.interp(q, angles - 6, pair)
            i = np.where(q <= 0, px, 0).argmax()
            j = np.where(q >= 0, px, 0).argmax()
            return 10 * np.log10(min(px[i], px[j]) / px[i : j + 1].min())

        worst = min(coarse(ph) for ph in np.arange(0, 0.15, 0.005))
        yield [rpm, az, label, dip, sep, spill, worst, 10 * np.log10(p[2].max())], pair


def injection(lib, arr):
    chunks = scene(m.s.lake(), 0)
    # Use only scatterers in and around this range gate.
    pts, w, k = chunks[0]
    keep = abs(np.linalg.norm(pts, axis=1) - 4.1) < 0.15
    bed = [(pts[keep], w[keep], k)]
    p, v, k = target(4.1, 3)[0]
    fish = [(p, v * 0.004, k)]
    angles = np.deg2rad(np.arange(0, 6.01, 0.05))
    ranges = np.array([4.1])
    for label, data in [("bed", bed), ("point", fish), ("both", bed + fish)]:
        raw = m.record(lib, arr, m.points(data, RPM), RPM, noise_seed=560)
        orig = m.focus(lib, arr, raw, RPM, angles, ranges)[:, 0]
        del raw
        clean = split(lib, data, 0, arr, angles, ranges).mean(2)[:, 0]
        print(
            label,
            10 * np.log10([orig[60], clean[60]]),
            np.rad2deg(angles[clean.argmax()]),
            flush=True,
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td, (m.OUT / "verify468.csv").open("w") as f:
        lib = m.build(td)
        arr = m.layout()
        writer = csv.writer(f)
        writer.writerow(
            [
                "tilt_deg",
                "rpm",
                "azimuth_deg",
                "method",
                "dip_db",
                "separation_cm",
                "sidelobe_db",
                "worst_grid_dip_db",
                "peak_db",
            ]
        )
        curves = {}
        for tilt in [8, 4, 2]:
            arr = m.layout(tilt)
            for rpm, az in [(0, 0), (10, 0), (10, 1.2357), (0, 2), (0, 5)]:
                for row, pair in pairs(lib, arr, rpm, az):
                    writer.writerow([tilt] + row)
                    if rpm == az == 0:
                        curves[str(tilt) + row[2]] = pair
                f.flush()
        np.savez(m.OUT / "pairs468.npz", **curves)
        injection(lib, m.layout())
