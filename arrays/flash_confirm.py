"""Freeze the chosen 8 cm swing and threshold, then change the rock."""

import csv

import numpy as np

from flash import CODES, LIMIT, decode, frames_for, write


def run(name):
    CODES["swing2"] = CODES["null"]
    with open(f"results/flash_{name}_angles.csv") as f:
        cut = float(
            next(x for x in csv.DictReader(f) if x["mode"] == "swing2")["threshold"]
        )
    out = []
    for label in ["fixed", "varied"]:
        rows = []
        for i in range(160):
            rng = np.random.default_rng(121000 + i)
            spacing = (
                np.random.default_rng(122000 + i).uniform(-0.2, 0.2)
                if label == "varied"
                else 0.13
            )
            bed, fish, noise, dep, r0 = frames_for(
                110000 + i, name, True, facet=spacing
            )
            mismatch = 10 ** (rng.normal(0, 0.5) / 20) * np.exp(
                1j * np.deg2rad(rng.normal(0, 5))
            )
            bed[:, 1] *= mismatch
            fish[:, 1] *= mismatch
            blank = decode(bed, noise, "swing2", LIMIT, track=True)[0]
            score, r, z, clip = decode(bed + fish, noise, "swing2", LIMIT, track=True)
            rows.append(
                [
                    blank > cut,
                    score > cut and abs(r - r0) <= 0.01 and abs(z - dep + 1) <= 0.2,
                    clip,
                ]
            )
        false, ok, clip = np.mean(rows, 0)
        out.append(
            {
                "design": name,
                "case": label,
                "n": len(rows),
                "threshold": cut,
                "false": 100 * false,
                "accepted": 100 * ok,
                "clip": clip,
            }
        )
        print(out[-1])
        write(f"results/flash_{name}_confirm.csv", out)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
