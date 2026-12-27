"""New seeds. Steering errors, an extended rock and independent motion."""

import numpy as np

from flash import CODES, LIMIT, decode, frames_for, write


def run(name, n=256, narrow=False):
    CODES["swing"] = CODES["null"]
    CODES["equal"] = (["linear", "low", "high"], [8 / 3] * 3)
    data = {}
    for i in range(n):
        bed, fish, noise, dep, dist = frames_for(93000 + i, name, True)
        rng = np.random.default_rng(94500 + i)
        mismatch = 10 ** (rng.normal(0, 0.5) / 20) * np.exp(
            1j * np.deg2rad(rng.normal(0, 5))
        )
        for p in (bed, fish):
            p[:, 1] *= mismatch
        variants = [
            ("one", False, False),
            ("one", True, False),
            ("null", False, False),
            ("null", True, False),
            ("null", True, True),
            ("null_full", True, True),
            ("equal", True, True),
            ("swing", True, True),
        ]
        if narrow:
            variants = [
                (m, False, t)
                for m, t in [
                    ("null", True),
                    ("swing", True),
                    ("equal", True),
                    ("null_full", True),
                ]
            ]
        for mode, broad, track in variants:
            for present in [False, True]:
                score, r, z, clip = decode(
                    bed + present * fish, noise, mode, LIMIT, broad=broad, track=track
                )
                ok = abs(r - dist) <= 0.01 and abs(z - dep + 1) <= 0.2
                data.setdefault((mode, broad, track, present), []).append(
                    [score, ok, clip]
                )
        if i % 32 == 0:
            print(i)
    rows = []
    for mode, broad, track, present in data:
        if not present:
            continue
        blank = np.array(data[mode, broad, track, False])[:, 0]
        cut = np.quantile(blank[: n // 2], 0.95)
        peak, loc, clip = np.array(data[mode, broad, track, True])[n // 2 :].T
        rows.append(
            {
                "design": name,
                "mode": mode,
                "broad": broad,
                "tracking": track,
                "n": len(loc),
                "false": 100 * np.mean(blank[n // 2 :] > cut),
                "located": 100 * loc.mean(),
                "accepted": 100 * np.mean((peak > cut) * loc),
                "clip": clip.mean(),
            }
        )
    suffix = "tracking" if narrow else "extra"
    write(f"results/flash_{name}_{suffix}.csv", rows)


if __name__ == "__main__":
    import sys

    run(sys.argv[1], narrow="narrow" in sys.argv)
