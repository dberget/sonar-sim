"""Replay the original five-band model on the matched randomized sectors."""

import csv
import tempfile

import numpy as np

from random_lakes import sector
from sonar_frames import DRAWS, EL, KINDS, SEEDS, p, rs
from sonar_images import score
from test_elements468 import target
from transmit468 import weight

m = p.m
OUT = m.OUT / "original468"
angles = np.ascontiguousarray(
    m.ANGLE[(m.ANGLE >= np.deg2rad(1.95) - 1e-9) & (m.ANGLE <= np.deg2rad(9.6) + 1e-9)]
)
arr = m.layout()
cal = np.random.default_rng(468)
gain = 10 ** (cal.normal(0, 0.4, (468, 1, 1)) / 20) * np.exp(
    1j * np.deg2rad(cal.normal(0, 3, (468, 1, 1)))
)


def draws(seed):
    rng = np.random.default_rng(seed + 100000)
    rng.normal(size=512)
    for _ in range(DRAWS):
        r, az, el = rng.uniform(28.5, 30.8), rng.uniform(-6, 6), rng.uniform(4, 8)
        delta = rng.uniform(-1, 1)
        ratio = 10 ** (-rng.uniform(0, 3) / 20)
        ph = rng.uniform(0, 2 * np.pi, 2)
        rng.normal(size=(2, 256, len(rs)))
        yield r, az, el, delta, ratio, ph


def point(lib, buf, sl, r, el, az, phase):
    # Use the same fractional arrival and receive calibration as m.record.
    q = m.points(target(r, el, az), p.RPM)
    buf[:, sl] = 0
    m.parallel(
        lib.collect,
        len(arr),
        1,
        m.BINS,
        m.FS,
        m.C,
        p.RPM * np.pi / 30,
        m.FREQ,
        arr,
        q,
        buf,
    )
    x = buf[:, sl] * gain * np.exp(1j * phase)
    h = np.exp(-0.5 * (np.fft.fftfreq(x.shape[1], 1 / m.FS) / 13000) ** 2)
    h /= h.mean()
    return np.fft.ifft(np.fft.fft(x, axis=1) * h[None, :, None], axis=1).astype("F")


def picture(lib, raw, ranges):
    power = m.focus(lib, arr, raw, p.RPM, angles, ranges)
    return np.stack([np.interp(EL, np.rad2deg(angles), v) for v in power.T], axis=1)


def run():
    OUT.mkdir(exist_ok=True)
    buf = np.zeros((468, m.BINS, 5), "F")
    with tempfile.TemporaryDirectory() as td, (OUT / "five_band.csv").open("w") as file:
        lib = m.build(td)
        w = csv.writer(file)
        w.writerow(
            ["kind", "seed", "draw", "count", "ts", "range", "az", "el", "hit", "pairs"]
        )
        for k, kind in enumerate(KINDS):
            first = 96000 + 100 * k
            samples = []
            for seed in range(first, first + SEEDS):
                chunks, _ = sector(kind, seed)
                raw = m.record(
                    lib, arr, m.points(chunks, p.RPM), p.RPM, noise_seed=seed
                )
                base = picture(lib, raw, rs)
                for j, (r, az, el, delta, ratio, ph) in enumerate(draws(seed)):
                    mid = round(r * 2 * m.FS / m.C)
                    sl = slice(mid - 64, mid + 64)
                    offset = np.rad2deg(p.D / (2 * r))
                    single = point(lib, buf, sl, r, el, az, ph[0])
                    pair = point(
                        lib, buf, sl, r, el - offset, az, ph[0]
                    ) + ratio * point(lib, buf, sl, r, el + offset, az + delta, ph[1])
                    sel = abs(rs - r) < 0.19
                    bg = raw[:, sl].copy()
                    for count, ts in [(0, -55), (1, -45), (1, -55), (2, -45), (2, -55)]:
                        im = base.copy()
                        if count:
                            raw[:, sl] = bg + weight(ts) * (
                                single if count == 1 else pair
                            )
                            im[:, sel] = picture(lib, raw, rs[sel])
                        w.writerow(
                            [kind, seed, j, count, ts, r, az, el, *score(im, r, el)]
                        )
                        if seed == first and j == 0:
                            samples.append(im)
                    raw[:, sl] = bg
            np.save(OUT / f"five_{kind}.npy", samples)
            file.flush()
            print(kind, flush=True)


if __name__ == "__main__":
    run()
