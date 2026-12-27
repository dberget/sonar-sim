"""Five separately recorded transmissions, fixed segment tilt and a moving hull."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

import adaptive as a
from flash import GRID, segment_patterns
from lake_strip import F, K, propagate

ROOT = Path("/tmp/lake_fan_v1")
SPLITS = {
    "fit": (510000, 240),
    "dev": (520000, 64),
    "cal": (530000, 256),
    "test": (540000, 384),
}
TIME = np.arange(-2, 3) * 0.06
TX = np.array([-0.04, 0.04, -0.04, 0.04, -0.04])


@lru_cache(None)
def patterns(name, i, tilt):
    dt = TIME[i]
    tx, rx = segment_patterns(name, dt)
    n = rx.shape[1]
    if tilt:
        # Integrate slanted elements around each unchanged acoustic center.
        u = (np.arange(48) + 0.5) * 0.12 / 48 - 0.06
        centers = dt * 1.5 + 0.04 + (np.arange(n) - (n - 1) / 2) * 0.12
        offsets = np.sin(np.deg2rad(np.linspace(-tilt, tilt, n)))
        p = centers[:, None] + u
        length = (p**2 - 2 * GRID[:, None, None] * p) / 80 + offsets[:, None] * u
        rx = np.exp(-K * F * length).mean(2)
    return tx[:, None] * rx * np.sqrt(2 / n)


def record(name, seed, tilt=0.22):
    data, t, (along, up), tx, _, _, rng = a.draw(seed, rough=True)
    r, x, z, *_ = data
    rows = []
    for i, dt in enumerate(TIME):
        r[-2] = t[0] + t[6] * dt
        z[-2] = t[1] + up * dt
        x[-2] = t[5] + along * dt
        gain = patterns(name, i, tilt)
        y = np.stack(
            [
                propagate(
                    data, TX[i], dt, True, 12, horizontal=(GRID, col), positions=a.Z
                )[:2]
                for col in gain.T
            ],
            -1,
        )
        rows.append(y * (tx if TX[i] > 0 else 1))
    shape = y.shape[-2:]
    ch = 10 ** (rng.normal(0, 0.4, shape) / 20) * np.exp(
        1j * np.deg2rad(rng.normal(0, 3, shape))
    )
    return (np.stack(rows) * ch).astype("complex64"), t


def worker(args):
    name, seed, tilt = args
    path = ROOT / f"{name}_{seed}_{tilt}.npz"
    if path.exists():
        return
    raw, t = record(name, seed, tilt)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, raw=raw, truth=t)
    tmp.replace(path)


if __name__ == "__main__":
    import sys

    assert a.SPAN == 320
    ROOT.mkdir(exist_ok=True)
    todo = []
    for key in sys.argv[1:] or SPLITS:
        start, n = SPLITS[key]
        todo.extend(
            (name, seed, tilt)
            for seed in range(start, start + n)
            for name in "AB"
            for tilt in ([0.22, 0] if key == "dev" else [0.22])
        )
    with ProcessPoolExecutor(max_workers=5, initializer=a.configure) as pool:
        for i, _ in enumerate(pool.map(worker, todo)):
            if i % 16 == 0:
                print(i, len(todo), flush=True)
