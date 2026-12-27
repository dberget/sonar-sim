"""Half-step rotation, different bed speckle and moving fish."""

import tempfile

import numpy as np

import ping468 as p
from spin468 import scene

HOLD = p.CACHE / "fresh"
if __name__ == "__main__":
    HOLD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        chunks = p.m.s.lake()
        xyz, w, k = chunks[0]
        rng = np.random.default_rng(785213)
        xyz = xyz + rng.normal(size=xyz.shape) * [0.03, 0.04, 0.008]
        chunks[0] = (xyz, w * rng.choice([-1, 1], size=len(w)), k)
        for n in p.STEPS:
            raw = p.record(lib, scene(chunks, n + 0.5))
            np.save(HOLD / f"lake{n}.npy", raw)
