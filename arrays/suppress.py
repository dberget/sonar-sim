"""Regularized deep-angle interference rejection for the forward overview."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

from hybrid_motion import INDEX, arr, p
from sun_bench import A, overview_bank
from sunfit468 import wave
from truth_context import FT


@lru_cache(16)
def inverse(r, rate, limit):
    # Build the steep-angle covariance independently of any simulator depth map.
    angles = np.arange(limit, 135.0, 0.32)
    phi = np.deg2rad(np.arange(-26.0, 27.0, 2.0))[None, :]
    t = np.deg2rad(angles[:, None])
    el = np.rad2deg(np.arcsin(np.sin(t) * np.cos(phi)))
    az = np.rad2deg(np.arctan2(np.sin(phi), np.cos(t) * np.cos(phi)))
    b = wave(arr, r, el, az).reshape(-1, len(arr)).astype(complex)
    return np.linalg.inv(b.T @ b.conj() / len(b) + 0.00075 * np.eye(len(arr)))


def banks():
    for i, j, b in overview_bank(arr):
        r = p.RANGES[(i + j) // 2]
        if r < 3 or r > 18:
            yield i, j, b, None
            continue
        ref = min([3.8, 5.5, 7.5, 9.5, 12.0, 16.0], key=lambda v: abs(v - r))
        d = wave(arr, r, A[: len(b)][A[: len(b)] < 57], r / p.C * p.RPM * 180 / 30)
        f = d.conj() @ inverse(ref, p.RPM, 60.0)
        # For the shallowest beams include mid-depth competitors as well.
        cut = min(len(d), int(32 / 0.15))
        f[:cut] = d[:cut].conj() @ inverse(ref, p.RPM, 39.0)
        f /= np.sum(f * d, axis=1)[:, None]
        yield i, j, b, f.astype("F")


def powers(v, blocks):
    raw = np.zeros((len(A), len(INDEX)), "f")
    fixed = raw.copy()
    for i, j, b, f in blocks:
        samples = v[:, i:j]
        energy = np.maximum(1e-20, (abs(samples) ** 2).mean(0))
        power = abs(b @ samples) ** 2
        raw[: len(b), i:j] = power * np.minimum(500 * power / energy, 1)
        fixed[: len(b), i:j] = raw[: len(b), i:j]
        if f is not None:
            q = abs(f @ samples) ** 2
            q *= np.minimum(500 * q / energy, 1) ** 2
            alpha = np.clip((57 - A[: len(f)]) / 6, 0, 1)[:, None]
            fixed[: len(f), i:j] += alpha * (
                np.minimum(q, fixed[: len(f), i:j]) - fixed[: len(f), i:j]
            )
    return raw, fixed


@lru_cache
def grid():
    x = np.linspace(-10, 150, 1560) * FT
    z = np.linspace(0, 25, 300)[:, None] * FT
    r = np.hypot(x, z)
    return np.array([np.rad2deg(np.arctan2(z, x)) / 0.15, (r - 0.25) / 0.025]), (
        r / 10
    ) ** 2.3 * 10 ** (0.04 * r / 10)


def render(power):
    coords, gain = grid()
    return 10 * np.log10(map_coordinates(power, coords, order=1) * gain + 1e-20)


def run():
    import csv
    import tempfile

    from fish_motion import CACHE, ROOT, SCENES, background, digitize
    from test_elements468 import target
    from transmit468 import weight
    from truth_context import KINDS, wide_scene

    assert len(arr) == 468 and np.ptp(arr[:, 0]) > 0.01
    with tempfile.TemporaryDirectory() as td, (ROOT / "streak.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "rpm",
                "point_db",
                "before_peak_db",
                "after_peak_db",
                "before_at_point_db",
                "after_at_point_db",
            ]
        )
        lib = p.m.build(td, "ping468.cpp")
        seed = 136000 + 100 * KINDS.index("rocks")
        bed = [c for c in wide_scene("rocks", seed) if c[2] == "bed"]
        for spin in [False, True]:
            p.RPM = 10 if spin else 0
            blocks = list(banks())
            base = background(lib, bed, 0)
            xyz, w, k = target(7.85, 8)[0]
            unit = background(lib, [(xyz, w, k)], 0)
            for ts in [None, -45, -30]:
                v = digitize(base if ts is None else base + weight(ts) * unit, seed, 0)
                maps = [render(q) for q in powers(v, blocks)]
                # 20-40 ft forward, 0-10 ft down. Test point at 25.5 ft by 3.6 ft.
                writer.writerow(
                    [
                        p.RPM,
                        ts or "bed",
                        *[q[:120, 293:488].max() for q in maps],
                        *[q[37:49, 339:353].max() for q in maps],
                    ]
                )
                file.flush()
            for scene in SCENES if spin else ["hold"]:
                result = []
                for n, v in enumerate(
                    np.load(CACHE / f"raw_{scene}.npy", mmap_mode="r")
                ):
                    raw, fixed = powers(v, blocks)
                    if n == 4:
                        np.save(
                            CACHE / f"compare_{scene}.npy",
                            np.stack([render(raw), render(fixed)]),
                        )
                    result.append(
                        np.clip((render(fixed) + 125) * 2, 0, 255).astype("uint8")
                    )
                np.save(CACHE / f"wide_{scene}.npy", result)
                print(scene, flush=True)


if __name__ == "__main__":
    run()
