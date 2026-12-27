"""Five phase-coherent slow-time looks at an already isolated range cell."""

import numpy as np

from simultaneous import C, F, spectra, write
from waves import DF

GRID = np.linspace(-0.04, 0.04, 321)


def schedules():
    rng = np.random.default_rng(72300)
    yield "even", np.arange(5) * 0.08
    count = 0
    while count < 512:
        t = np.r_[0, np.sort(rng.uniform(0, 0.32, 3)), 0.32]
        if np.min(np.diff(t)) >= 0.056:
            yield f"jitter{count}", t
            count += 1


def spectral():
    refs, energy = spectra("B", "opposed", 5, 0, 40, 5)
    assert abs(energy - 8) < 1e-6
    # 128 equal-power quadrature samples of broadside matched echo.
    amp = abs(refs.sum(0)) ** 2
    i = np.argsort(DF)
    return F + np.interp(
        (np.arange(128) + 0.5) / 128, np.cumsum(amp[i]) / amp.sum(), DF[i]
    )


def alias(times, f):
    dv = np.linspace(0.006, 0.08, 741)
    # Linear interpolation of the wideband autocorrelation envelope.
    t = times - times.mean()
    r = np.linspace(-0.025, 0.025, 4097)
    h = np.exp(4j * np.pi * r[:, None] * (f - F) / C).mean(1)

    def level(t):
        x = dv[:, None] * t
        return abs((np.interp(x, r, h) * np.exp(4j * np.pi * F * x / C)).mean(1))

    return [20 * np.log10(level(t).max()) for t in t]


def echo(x, f):
    return np.exp(4j * np.pi * x[..., None] * f / C).astype("complex64") / np.sqrt(
        5 * len(f)
    )


def test(times, f, jitter, clutter):
    # Range reference at mean epoch. Unknown target phase, no velocity label.
    t = times - times.mean()
    n = 2048
    rng = np.random.default_rng(74000)
    speeds = np.r_[
        np.zeros(n // 2), rng.choice([-1, 1], n // 2) * rng.uniform(0.006, 0.04, n // 2)
    ]
    error = rng.normal(0, jitter, (n, 5))
    x = t * speeds[:, None] + error
    data = echo(x, f)
    data += clutter * echo(error, f) * np.exp(2j * np.pi * rng.random((n, 1, 1)))
    data += (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape)) / np.sqrt(
        2 * 10**1.5
    )
    templates = echo(GRID[:, None] * t, f)
    score = abs(data.reshape(n, -1) @ templates.reshape(len(GRID), -1).conj().T)
    estimate = GRID[score.argmax(1)]
    err = abs(estimate - speeds)
    return {
        "jitter_mm": jitter * 1000,
        "clutter": clutter,
        "within3mm": 100 * np.mean(err[n // 2 :] <= 0.003),
        "false_motion": 100 * np.mean(abs(estimate[: n // 2]) > 0.003),
        "mae_mm": np.mean(err[n // 2 :]) * 1000,
    }


def run():
    f = spectral()
    schedules_list = list(schedules())
    levels = alias(np.array([t for _, t in schedules_list]), f)
    results = []
    for i in [0, 1, np.argmin(levels)]:
        name, t = schedules_list[i]
        for jitter, clutter in [(0.0001, 0), (0.0001, 1), (0.0005, 0)]:
            results.append(
                dict(
                    name=name,
                    t_ms=" ".join(f"{x * 1000:.2f}" for x in t),
                    alias_db=levels[i],
                    **test(t, f, jitter, clutter),
                )
            )
    write("results/ping_train.csv", results)


if __name__ == "__main__":
    run()
