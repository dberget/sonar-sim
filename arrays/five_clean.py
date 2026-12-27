"""Check forward sidelobes against the lower-frequency receive bands."""

import tempfile

import numpy as np

from livescope_fish import CACHE, KINDS, arr, m, wide_scene
from test_elements468 import target
from transmit468 import weight


def collect():
    seed = 136000 + 100 * KINDS.index("rocks")
    with tempfile.TemporaryDirectory() as td:
        lib = m.build(td)
        raw = m.record(
            lib, arr, m.points(wide_scene("rocks", seed), 0), 0, noise_seed=seed
        )

        def energy(v):
            indx = np.rint(2 * m.RANGE * m.FS / m.C).astype(int)
            return (abs(v[:, indx]) ** 2).mean(0)

        np.save(CACHE / "energy.npy", energy(raw))
        bands = m.focus(lib, arr, raw, 0, bands=True)
        np.testing.assert_allclose(bands.mean(2), np.load(CACHE / "base.npy"))
        np.save(CACHE / "bands.npy", bands)
        xyz, w, k = target(7.85, 8)[0]
        q = m.record(
            lib, arr, m.points([(xyz, w * weight(-45), k)], 0), 0, errors=False
        )
        window = (m.RANGE > 7.6) & (m.RANGE < 8.1)
        np.save(CACHE / "testenergy.npy", energy(raw + q)[window])
        np.save(
            CACHE / "test.npy",
            m.focus(
                lib, arr, raw + q, 0, m.ANGLE[:100].copy(), m.RANGE[window], bands=True
            ),
        )


if __name__ == "__main__":
    collect()


def clean(bands, energy, angle, ranges):
    # Suppress incoherent energy and cap single-band spikes in the near forward sector.
    avg = bands.mean(2)
    median = np.median(bands, axis=2)
    coherence = np.median(bands / np.maximum(energy, 1e-20), axis=2)
    reject = np.minimum(avg, median * 2) * np.minimum(1, 75 * coherence) ** 2
    blend = np.clip((np.deg2rad(55) - angle[:, None]) / np.deg2rad(10), 0, 1) * np.clip(
        (18 - ranges) / 2, 0, 1
    )
    return (1 - blend) * avg + blend * reject


def filtered():
    bands = np.load(CACHE / "bands.npy")
    x = clean(bands, np.load(CACHE / "energy.npy"), m.ANGLE, m.RANGE)
    sel = (m.RANGE > 7.6) & (m.RANGE < 8.1)
    a = np.load(CACHE / "test.npy")
    y = clean(a, np.load(CACHE / "testenergy.npy"), m.ANGLE[:100], m.RANGE[sel])
    for before, after in [
        (bands.mean(2)[:115, 240:475], x[:115, 240:475]),
        (a.mean(2)[48:59], y[48:59]),
    ]:
        print(10 * np.log10(before.max()), 10 * np.log10(after.max()))
    return x
