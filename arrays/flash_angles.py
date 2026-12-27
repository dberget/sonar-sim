"""Independent check of angular and intensity bracketing with moving targets."""

import numpy as np

from flash import CODES, LIMIT, decode, frames_for, write


def run(name, n=512):
    modes = ["one", "null", "swing", "swing2", "swing3", "swing-1", "equal"]
    for mode in modes[2:-1]:
        CODES[mode] = CODES["null"]
    CODES["equal"] = (["linear", "low", "high"], [8 / 3] * 3)
    stats = {m: [] for m in modes}
    for i in range(n):
        bed, fish, noise, dep, r0 = frames_for(96000 + i, name, True)
        rng = np.random.default_rng(98000 + i)
        mismatch = 10 ** (rng.normal(0, 0.5) / 20) * np.exp(
            1j * np.deg2rad(rng.normal(0, 5))
        )
        bed[:, 1] *= mismatch
        fish[:, 1] *= mismatch
        for mode in modes:
            empty = decode(bed, noise, mode, LIMIT, track=True)[0]
            peak, r, z, clip = decode(bed + fish, noise, mode, LIMIT, track=True)
            stats[mode].append(
                (empty, peak, abs(r - r0) <= 0.01 and abs(z - dep + 1) <= 0.2, clip)
            )
        if i % 64 == 0:
            print(i)
    rows = []
    for mode, data in stats.items():
        empty, pk, ok, clip = np.array(data).T
        cut = np.quantile(empty[: n // 2], 0.95)
        held = slice(n // 2, None)
        rows.append(
            {
                "design": name,
                "mode": mode,
                "n": n // 2,
                "threshold": cut,
                "false": 100 * np.mean(empty[held] > cut),
                "accepted": 100 * np.mean((pk[held] > cut) * ok[held]),
                "located": 100 * ok[held].mean(),
                "clip": clip[held].mean(),
            }
        )
    write(f"results/flash_{name}_angles.csv", rows)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
