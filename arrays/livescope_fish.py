"""Stationary five-band crossed-strip replay with three extended fish."""

import tempfile
from pathlib import Path

import numpy as np

from fish_scene import fish
from original_lakes import arr, gain, m
from truth_context import KINDS, wide_scene

OUT = m.OUT / "original468" / "fish"
CACHE = Path(tempfile.gettempdir()) / "original468_fish"


def simulate():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True, parents=True)
    seed = 136000 + 100 * KINDS.index("rocks")
    with tempfile.TemporaryDirectory() as td:
        lib = m.build(td)
        raw = m.record(
            lib, arr, m.points(wide_scene("rocks", seed), 0), 0, noise_seed=seed
        )
        base = m.focus(lib, arr, raw, 0)
        np.save(CACHE / "base.npy", base)
        print("bed", flush=True)
        buf = np.zeros_like(raw)
        sl = slice(4250, 5274)
        static = raw[:, sl].copy()
        h = np.exp(-0.5 * (np.fft.fftfreq(1024, 1 / m.FS) / 13000) ** 2)
        h /= h.mean()
        sel = (m.RANGE >= 27.5) & (m.RANGE <= 31.5)
        angles = m.ANGLE[:115].copy()
        frames = []
        for n in range(120):
            q = m.points(fish(n / 15, 0), 0)
            assert q[:, 3].min() > 27.7 and q[:, 3].max() < 31.3
            buf[:, sl] = 0
            m.parallel(
                lib.collect,
                len(arr),
                len(q),
                m.BINS,
                m.FS,
                m.C,
                0.0,
                m.FREQ,
                arr,
                q,
                buf,
            )
            x = buf[:, sl] * gain
            raw[:, sl] = static + np.fft.ifft(
                np.fft.fft(x, axis=1) * h[None, :, None], axis=1
            )
            frames.append(m.focus(lib, arr, raw, 0, angles, m.RANGE[sel]))
            if n % 10 == 0:
                print(n, flush=True)
            if n == 0:
                np.save(CACHE / "preview.npy", frames[0])
        np.save(CACHE / "ping.npy", frames)


if __name__ == "__main__":
    simulate()
