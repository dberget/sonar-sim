"""Estimate relative phase across two 55 ms-separated soundings using bottom returns."""

import numpy as np

from lake_strip import F, K, ang, book, freq, ft, propagate, scene, write


def lock(seed, terrain):
    rng = np.random.default_rng(seed + 905)
    data = scene(seed, terrain)
    refs, steer = book("pri")
    rng_noise = lambda: (
        (rng.normal(size=(len(freq), 8)) + 1j * rng.normal(size=(len(freq), 8)))
        * np.sqrt(10**-2.5 / 2)
    )
    mismatch = 10 ** (rng.uniform(-1.5, 1.5, 8) / 20) * np.exp(
        1j * np.deg2rad(rng.uniform(-8, 8, 8))
    )
    a, b = [
        propagate(data, pos, t)[:2].sum(0) * mismatch * ref[:, None]
        for pos, t, ref in zip([-0.04, 0.04], [0, 0.055], refs)
    ]
    a += rng_noise()
    # Estimate bed direction independently of the phase between pings.
    first = np.einsum("fak,fk->af", steer[:, :, :8].conj(), a) @ ft
    el = ang[np.median(abs(first), axis=1).argmax()]
    depth = data[-2]
    theta = np.arcsin(depth / 40)
    top = np.arcsin((depth - 1) / 40)
    # Despread cross spectrum, stripping the estimated TX baseline delay.
    s = steer[:, np.argmin(abs(ang - el))]
    n = rng_noise()
    ref_a = (s[:, :8].conj() * a).sum(1)
    for h in [-3, -1.5, -0.5, 0, 0.5, 1.5, 3]:
        for skew in [-15, 15]:
            phase = 1j * np.deg2rad(skew)
            shifted = (
                b * np.exp(phase + K * freq * 0.002 * h * np.sin(theta))[:, None] + n
            )
            ref_b = (s[:, 8:].conj() * shifted).sum(1)
            c = ref_b * ref_a.conj()
            # Estimate phase at carrier using frequency-domain zero-lag correlation.
            phi = np.angle(c.sum())
            target = phase + K * F * 0.002 * h * np.sin(top)
            for speed in (0, 0.1):
                raw = target.imag - 2 * K.imag * F * speed * 0.055
                post = raw - phi
                err = abs(np.angle(np.exp(1j * post)))
                yield (
                    (h, skew, speed),
                    (
                        abs(np.rad2deg(el - theta)),
                        np.cos(raw / 2) ** 2,
                        np.cos(post / 2) ** 2,
                        np.rad2deg(err),
                        err < np.pi / 4,
                    ),
                )


def run():
    rows = []
    for terrain in ("rock", "mud"):
        results = {}
        for i in range(192):
            for key, metrics in lock(83000 + i, terrain):
                results.setdefault(key, []).append(metrics)
        for (h, skew, speed), data in results.items():
            angle, before, after, error, ok = np.array(data).T
            rows.append(
                {
                    "terrain": terrain,
                    "heave_mm": h,
                    "skew_deg": skew,
                    "speed": speed,
                    "n": len(ok),
                    "bed_angle_median": np.median(angle),
                    "raw_power_pct": 100 * before.mean(),
                    "corrected_power_pct": 100 * after.mean(),
                    "median_error_deg": np.median(error),
                    "within45_pct": 100 * ok.mean(),
                }
            )
        write("results/relock.csv", rows)


if __name__ == "__main__":
    run()
