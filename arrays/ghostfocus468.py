"""Continuous-time, noise-free single-gate bistatic check with physical Tx array factor."""

import csv

import numpy as np

import elements468 as m
from spin468 import RPM, scene
from sweep468 import U
from test_elements468 import target


def gate(arr, bed):
    xyz, w, k = bed
    r = 4.1
    point, _, _ = target(r, 3)[0]
    keep = abs(np.linalg.norm(xyz, axis=1) - r) < 0.04
    xyz = np.vstack((xyz[keep], point))
    w = np.r_[w[keep], 0.004]
    pts = m.points([(xyz, w, k)], RPM)
    keep = pts[:, 4] != 0
    pts, xyz = pts[keep], xyz[keep]

    # Gate at the known transmit bearing. Receive head rotates before arrival.
    def path(x):
        return np.sqrt((x * x).sum(1)[:, None] + (arr * arr).sum(1) - 2 * x @ arr.T)

    tx = path(xyz) - pts[:, 3, None]
    tx -= tx[-1].copy()
    rx = path(pts[:, :3]) + pts[:, 3, None]
    rx -= rx[-1].copy()
    env = np.exp(-0.5 * (2 * np.pi * 13000 * rx / m.C) ** 2)
    weight = (1 - 0.8 * np.cos(2 * np.pi * U)) / np.sqrt(1.32)
    for j, f in enumerate(m.FREQ):
        gain = np.exp(-2j * np.pi * f * tx / m.C)
        echoes = (env * np.exp(-2j * np.pi * f * rx / m.C)).mean(1) * pts[:, 4 + j]
        for name, pattern in [
            ("broad", 1),
            ("focused", gain.mean(1)),
            ("edge", (gain * weight).mean(1)),
        ]:
            q = echoes * pattern
            yield [
                f / 1000,
                name,
                *20 * np.log10(np.abs([q[:-1].sum(), q[-1], q.sum()])),
            ]


if __name__ == "__main__":
    bed = scene(m.s.lake(), 0)[0]
    with (m.OUT / "ghostfocus468.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["tilt", "length_mm", "khz", "mode", "bed_db", "point_db", "together_db"]
        )
        for a, l in [(8, 146), (2, 146), (2, 136), (2, 124)]:
            for row in gate(m.layout(a, 2, l), bed):
                writer.writerow([a, l, *row])
