"""One sector of a centered, rotating head. Render distinct pings at slow speed."""

import tempfile
from pathlib import Path

import numpy as np

import elements468 as m
from lvs34_video import move

RPM = 10
DT = 1 / 15
STEPS = range(-5, 6)
CACHE = Path(tempfile.gettempdir()) / "sonar468_spin_v2"


def scene(chunks, n):
    a = np.deg2rad(6 * RPM * DT * n)
    out = []
    for p, w, kind in chunks[:1] + move(chunks[1:], n * DT):
        x, y, z = p.T
        q = np.column_stack(
            (x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z)
        )
        out.append((q, w, kind))
    return out


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    arr = m.layout()
    chunks = m.s.lake()
    with tempfile.TemporaryDirectory() as td:
        lib = m.build(td)
        for n in STEPS:
            path = CACHE / f"ping{n}.npy"
            if path.exists():
                continue
            pts = m.points(scene(chunks, n), RPM)
            raw = m.record(lib, arr, pts, RPM, noise_seed=560 + n)
            p = m.focus(lib, arr, raw, RPM)
            np.save(path, p)
            print(n, flush=True)
