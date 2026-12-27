"""Golden-angle receivers on the 45-degree face, dimensions in millimeters."""

import numpy as np

import ping468 as p


def geometry(width=124):
    if width == "X":
        return p.ARR.copy()
    count = 468
    if isinstance(width, str) and "@" in width:
        width, number = width.split("@")
        count = int(number)
    length = 124
    if isinstance(width, str):
        length, width = map(int, width.split("x"))
    radius = 0.5 * (length - 4)
    i = np.arange(count)
    t = np.pi * (3 - np.sqrt(5)) * i
    rho = np.sqrt((i + 0.5) / count)
    u = radius * rho * np.cos(t)
    x = (width - 4) * 0.5 * rho * np.sin(t)
    if width < 100:
        # Relax the spiral in element-size units to clear rectangular footprints.
        from itertools import product

        pos = np.column_stack((x, u)) / [3.5, 0.7]
        base = pos.copy()
        edges = np.array(
            [
                (i, j)
                for i, j in product(range(count), repeat=2)
                if i > j and abs(x[i] - x[j]) < 18 and abs(u[i] - u[j]) < 4
            ]
        )
        i, j = edges.T
        for _ in range(500):
            diff = pos[i] - pos[j]
            dist = np.linalg.norm(diff, axis=1)
            step = diff * (np.maximum(1.52 - dist, 0) * 0.35 / dist)[:, None]
            np.add.at(pos, i, step)
            np.add.at(pos, j, -step)
            pos += (base - pos) * 0.003
            pos = np.clip(
                pos,
                -np.array([(width - 3.5) / 7, radius / 0.7]),
                np.array([(width - 3.5) / 7, radius / 0.7]),
            )
        x, u = (pos * [3.5, 0.7]).T
        assert (abs(pos[i] - pos[j]).max(1) > 1).all()
    return np.column_stack((x, -u / np.sqrt(2), u / np.sqrt(2))) * 0.001


def cache(width, seed=785213):
    if width == "X" and seed == 785213:
        return p.CACHE / "fresh"
    return p.CACHE / f"sun_{width}_{seed}"


def simulate(width, seed=785213, shoal=False):
    import tempfile

    from spin468 import scene

    if width == "X":
        raise ValueError("Use joint_holdout.py for the X control")
    out = cache(width, seed)
    if shoal:
        out = out / "shoal"
    out.mkdir(parents=True, exist_ok=True)
    arr = geometry(width)
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        chunks = p.m.s.lake()
        xyz, w, k = chunks[0]
        rng = np.random.default_rng(seed)
        xyz = xyz + rng.normal(size=xyz.shape) * [0.03, 0.04, 0.008]
        if shoal:
            xyz[:, 2] -= 1.2 * np.exp(-(((xyz[:, 1] - 30) / 6) ** 2))
        chunks[0] = (xyz, w * rng.choice([-1, 1], size=len(w)), k)
        for n in p.STEPS:
            raw = p.record(lib, scene(chunks, n + 0.5), arr=arr)
            np.save(out / f"lake{n}.npy", raw)
            print(n, flush=True)


if __name__ == "__main__":
    import sys

    simulate(
        sys.argv[1] if "x" in sys.argv[1] else int(sys.argv[1]), *map(int, sys.argv[2:])
    )
