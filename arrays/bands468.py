import tempfile

import numpy as np

import elements468 as m
from spin468 import CACHE, RPM, STEPS, scene


def collect(n, lib, chunks, arr):
    pts = m.points(scene(chunks, n), RPM)
    raw = m.record(lib, arr, pts, RPM, noise_seed=560 + n)
    return [m.focus(lib, arr, raw, RPM, bands=True, taper=t) for t in [0, 0.86]]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        lib = m.build(td)
        chunks = m.s.lake()
        for n in sorted(STEPS, key=abs):
            b, h = collect(n, lib, chunks, m.layout())
            np.save(CACHE / f"bands{n}.npy", b)
            np.save(CACHE / f"taper{n}.npy", h)
            print(n, flush=True)
