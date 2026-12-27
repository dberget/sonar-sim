"""Paired AA image sweep using the same detector and crop as VISIBLE.md."""

import csv
import sys
import tempfile

import numpy as np

from hybrid_geometry import DESIGNS
from lake_sweep import ALTERNATE, FORWARD, IMAGE_OUT, LAYOUT, captures
from sonar_frames import DRAWS, KINDS, SEEDS, p, products
from sonar_gain import GAINS, sweep
from sonar_images import align, fusion, gated, score


def run(stage="screen", part=0, parts=1):
    assert LAYOUT in DESIGNS and FORWARD and not ALTERNATE
    start = {"screen": 96000, "fresh": 136000}[stage]
    folder = IMAGE_OUT / stage
    folder.mkdir(exist_ok=True)
    with (
        tempfile.TemporaryDirectory() as td,
        (folder / f"trials_{part}.csv").open("w") as file,
    ):
        lib = p.m.build(td, "ping468.cpp")
        w = csv.writer(file)
        w.writerow(
            ["kind", "seed", "draw", "count", "ts", "r", "az", "el", "hit", "pairs"]
        )
        for k, kind in enumerate(KINDS):
            if k % parts != part:
                continue
            gain = np.zeros((len(GAINS), 3), int)
            for seed in range(start + k * 100, start + k * 100 + SEEDS):
                now = captures(lib, kind, seed, DRAWS)
                old = captures(lib, kind, seed, DRAWS, True)
                frames = []
                for current, prior in zip(now, old, strict=True):
                    j, count, ts, r, az, e, x, _ = current
                    assert current[:3] == prior[:3]
                    im, c = products(x)
                    earlier, b = products(prior[6])
                    move = align(c, b)
                    out = gated(fusion(im, earlier, move), c, b, move)
                    w.writerow([kind, seed, j, count, ts, r, az, e, *score(out, r, e)])
                    if stage == "fresh":
                        hit, fp = sweep(out, "gated_AA", r, e)
                        if count == 2:
                            gain[:, int(ts == -55)] += hit
                        else:
                            gain[:, 2] += fp
                    if seed == start + k * 100 and j == 0:
                        group = gated(fusion(im, earlier, move), c, b, move, 0.45)
                        frames.append([im, out, group])
                if frames:
                    np.save(folder / f"{kind}.npy", frames)
            if stage == "fresh":
                np.savetxt(
                    folder / f"gain_{kind}.csv",
                    np.column_stack([GAINS, gain]),
                    fmt="%d",
                    delimiter=",",
                    header="db,hits45,hits55,false",
                    comments="",
                )
            file.flush()
            print(LAYOUT, kind, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], *map(int, sys.argv[2:]))
