"""Blind local range search with an extended bottom and image-source surface."""

from functools import lru_cache

import numpy as np

from simultaneous import C, F, K, Z, bars, geometry, spectra, write
from waves import DF, FS, N

I = np.where(abs(DF) <= 90000)[0]
freq = F + DF[I]
ang = np.deg2rad(np.arange(5, 38, 0.25))
vertical = np.sin(ang - np.deg2rad(20))
lags = np.arange(-32, 33) * 0.005
ft = np.exp(2 * K * DF[I, None] * lags).astype("complex64")


@lru_cache(None)
def geometry_cached(n):
    return geometry(n, 160)


def scene(seed, terrain):
    rng = np.random.default_rng(seed)
    dep = 40 * np.sin(np.deg2rad(rng.uniform(14, 32)))
    r = 40 + rng.uniform(-1.21, 1.21, 1936)
    x = r * rng.uniform(-0.018, 0.018, len(r))
    rough = terrain == "rock"
    z = dep + rng.normal(0, 0.035 if rough else 0.006, len(r))
    amp = np.exp(2j * np.pi * rng.random(len(r))) / np.sqrt(20)
    if not rough:
        amp *= 10 ** (-15 / 20)
    if terrain in ("boulder", "coincident"):
        r[0] = 40 + rng.uniform(-0.15, 0.15)
        x[0] = 0
        z[0] = dep - 0.45
        amp[0] = 10 ** (15 / 20)
    target = 40 + rng.uniform(-0.135, 0.135)
    if terrain == "coincident":
        r[0] = target
    return (
        np.r_[r, target, target],
        np.r_[x, 0, 0],
        np.r_[z, dep - 1, dep - 2],
        np.r_[amp, 0.15 * np.exp(2j * np.pi * rng.random(2))],
        dep,
        target,
    )


def propagate(data, pos, dt, mirror=True, rows=8, *, horizontal=None, positions=None):
    zrx = Z if rows == 8 else geometry_cached(rows)
    if positions is not None:
        zrx=np.asarray(positions)
        assert len(zrx)==rows
    r, x, z, amp, _, _ = data
    grid, gain = (
        horizontal
        if horizontal is not None
        else bars("B", 40, F, dt * 1.5, False, segments=3 if rows == 12 else 2)
    )
    # Use stationary segment phase reference within the short strip.
    value = amp * np.interp(x, grid, gain) * (0.25 * (40 / r) ** 2)
    out = np.zeros((3, rows, N), complex)
    for a, b in [(0, 0), (1, 0), (0, 1), (1, 1)] if mirror else [(0, 0)]:

        def ray(refl):
            h = -z - 0.5 if refl else z
            radius = np.sqrt(r * r + h * h - z * z)
            v = (
                h * np.cos(np.deg2rad(20))
                - np.sqrt(r * r - z * z - x * x) * np.sin(np.deg2rad(20))
            ) / radius
            return radius, v

        rt, t = ray(a)
        rr, v = ray(b)
        tx = np.sqrt(rt**2 + pos**2 - 2 * rt * t * pos)
        rx = np.sqrt(rr[:, None] ** 2 + zrx**2 - 2 * (rr * v)[:, None] * zrx)
        path = tx[:, None] + rx - 80
        w = (
            value
            * (-0.98) ** (a + b)
            * np.sinc(0.005 * t * F / C)
            * np.sinc(0.003 * v * F / C)
        )
        signal = w[:, None] * np.exp(-K * F * path)
        # Differential path delay about 40 m. Drop beyond strip support.
        signal[abs(path) > 2.95] = 0
        f = path * FS / C
        k = np.floor(f).astype(int)
        for shift, part in [(0, 1 - (f - k)), (1, f - k)]:
            np.add.at(
                out,
                (
                    np.r_[np.zeros(len(r) - 2, int), 1, 2][:, None],
                    np.arange(rows),
                    (k + shift) % N,
                ),
                signal * part,
            )
    return np.fft.fft(out, axis=-1)[:, :, I].transpose(0, 2, 1).astype("complex64")


@lru_cache(None)
def book(code, rows=8):
    zrx = Z if rows == 8 else geometry_cached(rows)
    ref = spectra(
        "B",
        "opposed" if code in ("pri", "isolated") else code,
        5,
        0,
        40,
        rx_area=0.12 * 0.003 if rows == 12 else None,
    )[0][:, I]
    pos = [0] if len(ref) == 1 else [-0.04, 0.04]
    delay = np.sqrt(40**2 + zrx**2 - 80 * vertical[:, None] * zrx) - 40
    signal = []
    for tx, v in zip(pos, ref):
        path = delay + (np.sqrt(40**2 + tx**2 - 80 * vertical * tx) - 40)[:, None]
        signal.append(v[:, None, None] * np.exp(-K * freq[:, None, None] * path))
    steer = (
        np.concatenate(signal, axis=2) if code in ("pri", "isolated") else sum(signal)
    )
    steer = steer.astype("complex64")
    steer /= np.linalg.norm(steer, axis=(0, 2))[None, :, None]
    return ref, steer


def decode(data, steer, clean=False):
    # Coarse bottom from bearing power pooled over every range. Remove its
    # complex amplitude independently at each frequency before point search.
    def image(y):
        base = np.einsum("fak,fk->af", steer.conj(), y)
        return base @ ft

    field = image(data)
    bed = np.median(abs(field), axis=1).argmax()
    beam = steer[:, bed]

    def remove(x, v):
        return (
            x
            - v
            * ((x * v.conj()).sum(1) / np.maximum((abs(v) ** 2).sum(1), 1e-20))[:, None]
        )

    residual = remove(data, beam)
    if clean:
        # Estimate the local clutter subspace using the bed direction derivative.
        tangent = remove(
            steer[:, min(bed + 1, len(ang) - 1)] - steer[:, max(0, bed - 1)], beam
        )
        residual = remove(residual, tangent)
        check = abs(image(residual)) ** 2
        if check.max() > 2:
            # A much stronger isolated echo can dominate the entire strip.
            obstacle = steer[:, check.max(1).argmax()]
            residual = remove(residual, remove(remove(obstacle, beam), tangent))
    scores = abs(image(residual)) ** 2
    scores[40 * (np.sin(ang[bed]) - np.sin(ang)) < 0.38] = 0
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    others = scores[:, j].copy()
    others[40 * abs(np.sin(ang[i]) - np.sin(ang)) < 0.38] = 0
    second = others.argmax()
    return scores[i, j], 40 + lags[j], (40 + lags[j]) * np.sin(ang[[bed, i, second]])


def run_scene(seed, terrain, mirror=True, rows=8, clean=False):
    data = scene(seed, terrain)
    _, _, _, _, dep, r = data
    waves = [
        propagate(data, *p, mirror, rows)
        for p in [(0, 0), (-0.04, 0), (0.04, 0), (0.04, 0.055)]
    ]
    rng = np.random.default_rng(seed + 200000)
    noise = (
        rng.normal(size=(2, len(I), rows)) + 1j * rng.normal(size=(2, len(I), rows))
    ) * np.sqrt(10**-2.5 / 2)
    for code in ["linear", "opposed", "relay", "pri", "isolated"]:
        refs, steer = book(code, rows)
        parts = [
            r0[None, :, None] * waves[k]
            for r0, k in zip(refs, {"linear": [0], "pri": [1, 3]}.get(code, [1, 2]))
        ]
        y = (
            np.concatenate(parts, axis=-1)
            if code in ("pri", "isolated")
            else sum(parts)
        )
        y[0] += (
            np.concatenate(noise, axis=1) if code in ("pri", "isolated") else noise[0]
        )
        for count, field in enumerate(np.cumsum(y, axis=0)):
            peak, range0, depths = decode(field, steer, clean)
            loc = abs(range0 - r) <= 0.01
            ok = loc and (
                abs(depths[0] - dep) <= 0.2 and abs(depths[1] - dep + 1) <= 0.2
                if count == 1
                else np.max(abs(np.sort(depths[1:]) - [dep - 2, dep - 1])) <= 0.2
            )
            yield code, count, (peak, loc, ok)


def run(n=256, channels=8, clean=False, coincident=False):
    rows = []
    for terrain in ["coincident"] if coincident else ["rock", "mud", "boulder"]:
        results = {}
        for s in range(n):
            for code, c, row in run_scene(
                (85000 if clean else 81000) + s, terrain, rows=channels, clean=clean
            ):
                results.setdefault((code, c), []).append(row)
            if s % 32 == 0:
                print(terrain, s)
        for code in ["linear", "opposed", "relay", "pri", "isolated"]:
            empty = np.array(results[code, 0])[:, 0]
            cut = np.quantile(empty[: n // 2], 0.95)
            for c in [1, 2]:
                peak, loc, ok = np.array(results[code, c])[n // 2 :].T
                rows.append(
                    {
                        "terrain": terrain,
                        "code": code,
                        "targets": c,
                        "n": len(loc),
                        "false_window": 100 * np.mean(empty[n // 2 :] > cut),
                        "range_pct": 100 * loc.mean(),
                        "depths_pct": 100 * ok.mean(),
                        "accepted_pct": 100 * np.mean((peak > cut) * ok),
                    }
                )
        prefix = "coincident" if coincident else "strip"
        write(f"results/{prefix}_{channels}_{int(clean)}.csv", rows)


if __name__ == "__main__":
    run()
