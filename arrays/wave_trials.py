"""Five independent frequency windows from the sampled matched-filter spectrum."""

import numpy as np
import torch

from aperture import coherent_table, geometry
from lake3d import F, mul, phasor
from stack import write
from waves import DF, FS, L, N, emit, model, patterns
from wild import BW, evaluate, measure


def windows(ref, device):
    indices = np.clip(np.floor((DF + 75000) / 30000), 0, 4)
    corr = []
    power = []
    for j in range(5):
        p = abs(ref) ** 2 * (indices == j)
        power.append(5 * p.sum() / (N * L))
        # Keep edge spill in the nearest window and strip the carrier.
        c = np.fft.ifft(p) * N / p.sum()
        corr.append(np.stack((c.real, c.imag), -1))
    table = torch.tensor(np.array(corr), dtype=torch.float32, device=device)

    def gate(delay, bw, count, j, center):
        x = -delay * FS
        i = x.floor().long()
        fraction = (x - x.floor()).unsqueeze(-1)
        envelope = table[j, i % N] * (1 - fraction) + table[j, (i + 1) % N] * fraction
        return mul(envelope, phasor(-2 * np.pi * F * delay))

    return 10 * np.log10(power), gate


def run():
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    z = geometry(12, 160)
    table = coherent_table(40, z, device, BW, True)
    rows = []
    for name in "AB":
        channel = model(name)
        for label, f, taper in patterns(channel):
            if label not in (
                "linear",
                "triangle",
                "sine3",
                "faster_sine",
                "hops",
                "tan_0.4",
                "dwell_0.5_1_1",
                "linear_0.4",
            ):
                continue
            ref, _ = emit(f, taper, *channel)
            curve, gate = windows(ref, device)
            _, x, y = next(
                measure(
                    name,
                    z,
                    table,
                    device,
                    range(41000, 41008),
                    {"wave": curve},
                    gate_function=gate,
                )
            )
            rows.append(
                dict(design=name, wave=label, **evaluate(x, y, (5, 0.015, 0.05, False)))
            )
            print(rows[-1])
            write("results/wave_trials.csv", rows)


if __name__ == "__main__":
    run()
