"""Matched HDR exposures around a strong point return. All ranges in metres."""

from functools import lru_cache

import numpy as np

from lake_strip import I, ang, freq, ft, geometry_cached, lags, propagate, scene
from simultaneous import F, K, spectra, write

Z = geometry_cached(12)
GRID = np.linspace(-1, 1, 1025)
# Despread 180 kHz complex passband, 4 ms window, common receiver reference.
NB = 12
IX = np.argsort(freq)[:-1].reshape(NB, -1)
FC = freq[IX].mean(1)
V = np.sin(ang - np.deg2rad(20))
SIGMA = 10 ** (-25 / 20)
LIMIT = 0.25
TIME = np.array([-0.06, 0, 0.06])
CODES = {
    "one": (["linear"], [8]),
    "repeat": (["linear"] * 3, [8 / 3] * 3),
    "bracket": (["linear"] * 3, [0.5, 2, 5.5]),
    "bands": (["linear", "low", "high"], [0.5, 2, 5.5]),
    "scan": (["linear", "low", "high"], [0.5, 2, 5.5]),
    "null": (["linear", "low", "high"], [0.5, 2, 5.5]),
    "null_full": (["linear", "linear", "linear"], [0.5, 2, 5.5]),
}


def delta(z, v):
    return np.sqrt(1600 + z * z - 80 * v * z) - 40


def steer(f, v):
    return np.exp(-K * f[..., None] * delta(Z, v[..., None])).astype("complex64")


RX = steer(FC[:, None], V[None, :])


@lru_cache(None)
def segment_patterns(name, dt):
    s, length = {"A":(2,0.24),"B":(3,0.36),"simple":(1,0.12)}[name]

    def bar(size, n, pos):
        u = (np.arange(96) + 0.5) * size / 96 - size / 2
        phase = (pos + u) ** 2 - 2 * GRID[:, None] * (pos + u)
        return np.exp(-K * F * phase / 80).reshape(len(GRID), n, -1).mean(2)

    center = 1.5 * dt
    tx = bar(0.1, 1, center - 0.04)[:, 0]
    rx = bar(length, s, center + 0.04)
    return tx,rx

@lru_cache(None)
def horizontal(name,dt):
    tx,rx=segment_patterns(name,dt)
    s=rx.shape[1]
    w = rx[512].conj() / np.linalg.norm(rx[512])
    y = tx * (rx * w).sum(1) * np.sqrt(min(1., 2 / s))
    return GRID, y * np.exp(-1j * np.angle(y[512]))


@lru_cache(None)
def pulse(code):
    v, e = spectra("B", code, 5, 0, 40, rx_area=0.12 * 0.003)
    assert abs(e - 8) < 1e-6
    return v[0, I].astype("complex64")


def limiter(y, limit):
    if np.isinf(limit):
        return y, 0.0
    x = np.fft.ifft(y[np.argsort(freq)], axis=0, norm="ortho")
    magnitude = abs(x)
    ratio = np.minimum(1, limit / np.maximum(magnitude, 1e-12))
    out = np.empty_like(y)
    out[np.argsort(freq)] = np.fft.fft(x * ratio, axis=0, norm="ortho")
    return out, float((ratio < 1).mean())


def estimate(y):
    # Estimate rock bearing across the full band. Refine off-grid using
    # residual phase slope after removing the coarse spherical wavefront.
    sample = y[IX[:, ::5]]
    matched = np.einsum("bkc,bac->bka", sample, RX.conj())
    v = V[(abs(matched) ** 2).sum((0, 1)).argmax()]
    for _ in range(2):
        aligned = y * steer(freq, np.asarray(v)).conj()
        cross = aligned * aligned.mean(1, keepdims=True).conj()
        denom = (abs(cross) * (freq[:, None] * K.imag * Z) ** 2).sum()
        v += (cross.imag * (freq[:, None] * K.imag * Z)).sum() / max(denom, 1e-9)
    return v


def txmix(mode, index, v, f):
    if index == 0 or mode in ("one", "repeat", "bracket", "bands"):
        return np.ones_like(f), np.zeros_like(f)
    # Steer the broadside maximum to either side of the estimated reflector,
    # or place the exact two-source cancellation there via true time delay.
    direction = v + ([0, -0.009, 0.009][index] if mode == "scan" else 0)
    if mode.startswith("swing"):
        step = 0.001 if mode == "swing" else float(mode[5:]) * 0.001
        direction = v + [0, -step, step][index]
    sign = 1 if mode == "scan" else -1
    return np.ones_like(f) / np.sqrt(2), sign * np.exp(
        K * f * (delta(0.04, direction) - delta(-0.04, direction))
    ) / np.sqrt(2)


def image(y, code, mode, index, v, remove=True, broad=False):
    # Null the estimated direct and specular image directions in each bin.
    if remove:
        a = steer(freq, np.asarray(v))
        theta = np.arcsin(v) + np.deg2rad(20)
        mirror = -np.arctan2(40 * np.sin(theta) + 0.5, 40 * np.cos(theta))
        b = steer(freq, np.sin(mirror - np.deg2rad(20)))

        def project(x, u):
            return (
                x
                - u
                * ((x * u.conj()).sum(1) / np.maximum((abs(u) ** 2).sum(1), 1e-10))[
                    :, None
                ]
            )

        b = project(b, a)
        y = project(project(y, a), b)
        if broad:
            # Locally broaden the rejection region against nearby rock facets.
            tangent = project(project(a * Z, a), b)
            y = project(y, tangent)
    ref = pulse(code)
    # Resolve delay within each frequency slice before angular combination.
    x = (y * ref.conj()[:, None])[IX]
    comp = x.transpose(0, 2, 1) @ ft[IX]
    t1, t2 = txmix(mode, index, v, FC[:, None])
    pat = t1 * np.exp(-K * FC[:, None] * delta(-0.04, V)) + t2 * np.exp(
        -K * FC[:, None] * delta(0.04, V)
    )
    m = RX * pat[..., None]
    gains = (abs(ref[IX]) ** 2).sum(1)
    norm = (gains[:, None] * (abs(m) ** 2).sum(2)).sum(0)
    field = (m.conj() @ comp).sum(0)
    return abs(field) ** 2 / np.maximum(norm[:, None], 1e-10) / SIGMA**2


def decode(frames, noise, mode, limit, remove=True, *, broad=False, track=False):
    codes, energy = CODES[mode]
    fused = 0.0
    speeds = np.array([-0.15, -0.075, 0, 0.075, 0.15]) if track else np.array([0])
    weights = 0.0
    clipped = []
    v = 0.0
    for j, (code, mj) in enumerate(zip(codes, energy)):
        t = 1 if mode == "one" else j
        x1, x2 = txmix(mode, j, v, freq)
        drive = pulse(code) * np.sqrt(mj / 8)
        y = (
            drive[:, None] * (x1[:, None] * frames[t, 0] + x2[:, None] * frames[t, 1])
            + noise[t]
        )
        y, rate = limiter(y, limit)
        if j == 0:
            v = estimate(y)
        # Exposure confidence falls as the analog channel runs out of headroom.
        w = np.sqrt(mj) / (1 + 100 * rate)
        img = image(y, code, mode, j, v, remove, broad)
        # Accumulate each candidate trajectory in range relative to middle ping.
        if track:
            loc = np.arange(len(lags))[None, :] + speeds[:, None] * TIME[t] / 0.005
            bins = np.floor(loc).astype(int)
            mix = loc - bins
            power = (1 - mix) * img[:, bins.clip(0, len(lags) - 1)] + mix * img[
                :, (bins + 1).clip(0, len(lags) - 1)
            ]
            img = power * ((loc >= 0) & (loc <= len(lags) - 1))
        fused += w * img
        weights += w
        clipped.append(rate)
    score = fused / weights
    if track:
        score = score.max(1)
    rock_angle = np.arcsin(v) + np.deg2rad(20)
    score[40 * (np.sin(rock_angle) - np.sin(ang)) < 0.25] = 0
    a, r = np.unravel_index(score.argmax(), score.shape)
    return (
        score[a, r],
        40 + lags[r],
        (40 + lags[r]) * np.sin(ang[a]),
        np.mean(clipped) * 100,
    )


def frames_for(seed, name, stress=False, *, facet=0.13):
    rng = np.random.default_rng(seed + 61000)
    data = scene(seed, "coincident")
    r, x, z, amp, dep, dist = data
    if stress:
        # A rough obstacle with a second glint, common calibration error and a
        # fish crossing the center range at 10 cm/s radial velocity.
        r[1] = dist + 0.004
        x[1] = 0.06
        z[1] = dep - 0.45 + facet
        amp[1] = abs(amp[0]) * 0.3 * np.exp(2j * np.pi * rng.random())
    noise = (
        (rng.normal(size=(3, len(I), 12)) + 1j * rng.normal(size=(3, len(I), 12)))
        * SIGMA
        / np.sqrt(2)
    )
    ch = np.ones((1, 1, 12))
    if stress:
        ch = 10 ** (rng.normal(0, 0.4, 12) / 20) * np.exp(
            1j * np.deg2rad(rng.normal(0, 3, 12))
        )
    frames = []
    for dt in TIME:
        if stress:
            r[-2] = dist + 0.1 * dt
        waves = [
            propagate(data, pos, dt, True, 12, horizontal=horizontal(name, dt))[:2]
            for pos in (-0.04, 0.04)
        ]
        frames.append(waves)
    data = np.array(frames) * ch
    return data[:, :, 0], data[:, :, 1], noise, dep, dist


def one(seed, name, stress=False):
    bed, point, noise, dep, dist = frames_for(seed, name, stress)
    for cap in [np.inf, LIMIT]:
        for mode in CODES:
            for present in [False, True]:
                score, r, z, clip = decode(bed + present * point, noise, mode, cap)
                ok = abs(r - dist) <= 0.01 and abs(z - dep + 1) <= 0.2
                yield (
                    ("linear" if np.isinf(cap) else "limited", mode, present),
                    (score, float(ok), clip),
                )


def run(name, n=256, stress=False):
    data = {}
    for i in range(n):
        for k, x in one(91000 + i, name, stress):
            data.setdefault(k, []).append(x)
        if i % 16 == 0:
            print(name, stress, i)
    out = []
    for regime in ("linear", "limited"):
        for mode in CODES:
            blank = np.array(data[regime, mode, False])[:, 0]
            cut = np.quantile(blank[: n // 2], 0.95)
            scores, ok, clip = np.array(data[regime, mode, True])[n // 2 :].T
            out.append(
                {
                    "design": name,
                    "stress": int(stress),
                    "receiver": regime,
                    "mode": mode,
                    "n": n // 2,
                    "threshold": cut,
                    "false": 100 * np.mean(blank[n // 2 :] > cut),
                    "located": 100 * np.mean(ok),
                    "accepted": 100 * np.mean((scores > cut) * ok),
                    "clip": clip.mean(),
                }
            )
    write(f"results/flash_{name}_{int(stress)}.csv", out)


if __name__ == "__main__":
    import sys

    run(sys.argv[1], stress="stress" in sys.argv)
