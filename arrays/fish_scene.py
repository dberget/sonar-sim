"""Finite fish for the annotated movie. Lengths in metres."""

from functools import lru_cache

import sys
from pathlib import Path

import numpy as np

from hybrid_motion import targets, weight
sys.path.append(str(Path(__file__).resolve().parent.parent))
from mapping import fish3d

FISH = [("pike", 1.05, 23), ("perch or walleye", 0.72, -28), ("pike", 1.15, 32)]


@lru_cache
def body(i):
    kind, length, yaw = FISH[i]
    xyz, w = fish3d.make(length, np.deg2rad(yaw), 0.03, 193 + i, n=5200, kind=kind)
    return xyz.numpy(), w.numpy() * weight([-31, -34, -30][i]) / np.linalg.norm(
        w.numpy()
    )


def fish(dt, heading):
    chunks = []
    for i, (r, e, a, _, _) in enumerate(targets(dt, heading)):
        xyz, w = body(i)
        local = xyz.copy()
        length = FISH[i][1]
        u = np.clip(local[:, 0] / length + 0.5, 0, 1)
        local[:, 1] += 0.055 * length * u**2 * np.sin(9 * dt + 4 * u + i)
        h = np.deg2rad(heading)
        local = local @ np.array(
            [[np.cos(h), np.sin(h), 0], [-np.sin(h), np.cos(h), 0], [0, 0, 1]]
        )
        el, az = np.deg2rad([e, a])
        center = r * np.array(
            [np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]
        )
        chunks.append((local + center, w, "fish"))
    return chunks
