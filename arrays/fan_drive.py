"""Check the nominal electrical drive against the existing waveform model."""

import numpy as np

from simultaneous import DF, FS, PASS, F, L, N, Stack, U


def drive():
    tx = Stack("PZT", 4.4, "filled", "light").solve(F + DF[PASS], 0.1 * 0.005)
    env = np.sin(np.minimum(np.minimum(U, 1 - U) / 0.04, 1) * np.pi / 2) ** 2
    x = env * np.exp(2j * np.pi * 75000 * np.cumsum(2 * U - 1) / FS)
    v = np.fft.fft(np.pad(x, (3072, 3072))) * PASS
    i = v.copy()
    i[PASS] *= tx["y"]
    e = np.vdot(v, i).real / (N * L)
    return np.array([abs(np.fft.ifft(z)).max() for z in [v, i]]) / np.sqrt(e)


if __name__ == "__main__":
    peaks = drive()
    for m in [8, 40, 160]:
        print(m, "mJ/burst, peak V and A", peaks * np.sqrt(m / 5))
    print("mJ/burst at existing limits", 5 * min([140, 0.85] / peaks) ** 2)
