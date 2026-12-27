"""Single-cell speed discrimination from a simultaneous ping with unknown range."""

import numpy as np

from simultaneous import spectra, write
from waves import DF, PASS, C, F, T


def doppler(ref, v):
    s = (C + v) / (C - v)
    echo = np.interp(T * s, T, np.fft.ifft(ref), left=0, right=0)
    return np.fft.fft(echo * np.exp(2j * np.pi * F * (s - 1) * T))[PASS]


def test(name, code, seed=57000, n=1024):
    # One broadside point after angular focusing. Carrier phase is unknown.
    refs, _ = spectra(name, code, 5, 0, 40)
    ref = refs.sum(0)
    norm = np.linalg.norm(ref)
    f = DF[PASS]
    lags = np.arange(-20, 21) * 0.0005
    bank = np.concatenate(
        [
            doppler(ref, v)[None, :] * np.exp(-4j * np.pi * f * lags[:, None] / C)
            for v in (-1, -0.5, 0, 0.5, 1)
        ]
    )
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    bank = bank.astype("complex64")
    rng = np.random.default_rng(seed)
    speeds = np.r_[
        np.zeros(n // 2), rng.choice([-1, 1], n // 2) * rng.uniform(0.4, 1.1, n // 2)
    ]
    echo = np.stack([doppler(ref, v) for v in speeds]) / norm
    offsets = rng.uniform(-0.006, 0.006, (n, 1))
    echo *= np.exp(-4j * np.pi * f * offsets / C + 2j * np.pi * rng.random((n, 1)))
    clutter = (
        ref[PASS]
        / norm
        * np.exp(
            -4j * np.pi * f * rng.uniform(-0.006, 0.006, (n, 1)) / C
            + 2j * np.pi * rng.random((n, 1))
        )
    )
    noise = (rng.normal(size=echo.shape) + 1j * rng.normal(size=echo.shape)) / np.sqrt(
        2
    )
    for snr in [10, 20]:
        for relative in (0, 1):
            y = echo + relative * clutter + noise * 10 ** (-snr / 20)
            score = abs(y.astype("complex64") @ bank.conj().T)
            estimate = score.argmax(1) // len(lags) - 2
            yield {
                "design": name,
                "code": code,
                "snr": snr,
                "static_amp": relative,
                "n": n,
                "stationary_false": 100 * np.mean(estimate[: n // 2] != 0),
                "direction": 100
                * np.mean(np.sign(estimate[n // 2 :]) == np.sign(speeds[n // 2 :])),
                "mae": np.mean(abs(estimate * 0.5 - speeds)),
            }


if __name__ == "__main__":
    rows = []
    for name in "AB":
        for code in [
            "linear",
            "opposed",
            "split",
            "hybrid",
            "triple",
            "golay",
            "sine",
            "overlap",
            "relay",
        ]:
            rows.extend(test(name, code))
            write("results/sim_motion.csv", rows)
