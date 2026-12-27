import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import adaptive as a
from fan import acquire, load, process
from fan_capture import ROOT, SPLITS


def extract(args):
    name, seed, tilt, energy = args
    dest = ROOT / f"features_{name}_{seed}_{tilt}_{energy}.npz"
    if dest.exists():
        return
    raw, truth = load(name, seed, tilt)
    limit = {8: 0.25, 40: 2, 160: 4}[energy]
    pair = acquire(raw, seed, energy, limit)
    rows = [process(y, name, tilt, True) for y, c in pair]
    scores, x, beam = map(np.array, zip(*rows))
    np.savez(
        dest, scores=scores, x=x, beam=beam, truth=truth, clip=[c for y, c in pair]
    )


if __name__ == "__main__":
    assert a.SPAN == 320
    todo = []
    for key in sys.argv[1:]:
        start, n = SPLITS[key]
        todo.extend(
            (name, seed, tilt, energy)
            for seed in range(start, start + n)
            for name in "AB"
            for tilt in ([0.22, 0] if key == "dev" else [0.22])
            for energy in (8, 40, 160)
        )
    with ProcessPoolExecutor(max_workers=4, initializer=a.configure) as pool:
        for i, _ in enumerate(pool.map(extract, todo)):
            if i % 32 == 0:
                print(i, len(todo), flush=True)
