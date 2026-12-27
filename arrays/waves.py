"""Complex baseband pulse compression with stack loading and wideband Doppler."""

import numpy as np
from numpy.fft import fft, fftfreq, ifft

from lake3d import C, F
from link import Budget
from stack import AREAS, Stack, levels, write

FS = 2048000
N = 8192
L = 2048
U = (np.arange(L) + 0.5) / L
T = (np.arange(N) - N // 2) / FS
R = T * C / 2
DF = fftfreq(N, 1 / FS)
PASS = abs(DF) <= 160000


def patterns(channel=None):
    yield "linear", 2 * U - 1, 0.04
    yield "triangle", 1 - 4 * abs(U - 0.5), 0.04
    yield "sine3", np.sin(6 * np.pi * U), 0.04
    yield "faster_sine", np.sin(2 * np.pi * (U + 4 * U**2)), 0.04
    yield (
        "hops",
        np.array([0, 4, 2, 1, 5, 3, 6])[np.floor(U * 7).astype(int)] / 3 - 1,
        0.04,
    )
    for cycles in [1, 2, 3, 5, 9]:
        for a in [-0.9, -0.6, -0.3, 0.3, 0.6, 0.9, 1.5, 3, 6]:
            f = 2 * U - 1 + a * np.sin(2 * np.pi * cycles * U) / (np.pi * cycles)
            for taper in [0.04, 0.2, 0.4]:
                yield (
                    f"ripple_{cycles}_{a}_{taper}",
                    f / max(1, abs(f).max()),
                    taper,
                )
    for a in [0.04, 0.2, 0.4]:
        yield f"linear_{a}", 2 * U - 1, a
    for a in [0.2, 0.4, 0.6, 0.8, 0.95]:
        yield f"tan_{a}", np.tan(a * np.pi * (U - 0.5)) / np.tan(a * np.pi / 2), 0.04

    if channel is not None:
        # Spend more time where the equalized received spectrum needs energy.
        _, transfer = channel
        x = np.linspace(-1, 1, 2049)
        response = (
            np.interp(x * 75000, np.fft.fftshift(DF), abs(np.fft.fftshift(transfer)))
            ** 2
        )
        response /= response.mean()
        for edge in [0.01, 0.05, 0.1, 0.2, 0.35, 0.5]:
            for order in [1, 2, 4, 8]:
                for correction in [0, 1]:
                    density = (
                        edge + (1 - edge) * np.cos(np.pi * x / 2) ** order
                    ) / response**correction
                    cdf = np.r_[0, np.cumsum(density[1:] + density[:-1])]
                    yield (
                        f"dwell_{edge}_{order}_{correction}",
                        np.interp(U, cdf / cdf[-1], x),
                        0.025,
                    )


def model(design):
    f = F + DF[PASS]
    tx = Stack("PZT", 4.4, "filled", "light").solve(f, AREAS["TX"])
    rx = Stack("PZT", 4.8, "epoxy", "light").solve(f, AREAS[design])
    y = np.zeros(N, complex)
    y[PASS] = tx["y"]
    transfer = np.zeros(N, complex)
    phase = tx["velocity"] * rx["rvs"]
    transfer[PASS] = (
        10 ** (levels(Budget(design), f, tx, rx, 1) / 20) * phase / abs(phase)
    )
    return y, transfer


def emit(f, taper, y, transfer):
    envelope = np.sin(np.minimum(np.minimum(U, 1 - U) / taper, 1) * np.pi / 2) ** 2
    x = envelope * np.exp(2j * np.pi * 75000 * np.cumsum(f) / FS)
    v = fft(np.pad(x, (3072, 3072))) * PASS
    watts = (abs(v) ** 2 * y.real).sum() / (N * L)
    gain = min(
        np.sqrt(8 / watts), 140 / np.max(abs(ifft(v))), 0.85 / np.max(abs(ifft(v * y)))
    )
    return v * gain * transfer, watts * gain**2


def profile(ref, speed):
    # Frozen channel, time compression about pulse midpoint plus carrier shift.
    if speed:
        ratio = (C + speed) / (C - speed)
        echo = np.interp(T * ratio, T, ifft(ref), left=0, right=0) * np.exp(
            2j * np.pi * F * (ratio - 1) * T
        )
        data = fft(echo)
    else:
        data = ref
    return np.fft.fftshift(abs(ifft(data * ref.conj()))) / L


def db(x):
    return 20 * np.log10(np.maximum(1e-14, x))


def metrics(ref, velocities):
    zero = profile(ref, 0)
    peak = np.max(zero)
    crossings = np.flatnonzero(zero[N // 2 :] < peak / np.sqrt(2))
    i = crossings[0] + N // 2
    width = 2 * np.interp(
        peak / np.sqrt(2), zero[i - 1 : i + 1][::-1], R[i - 1 : i + 1][::-1]
    )
    ghost = []
    bias = []
    loss = []
    for speed in velocities:
        a = profile(ref, speed)
        pos = R[a.argmax()]
        ghost.append(db(np.max(a[abs(R - pos) > 0.01]) / np.max(a)))
        bias.append(abs(pos) * 1000)
        loss.append(-db(np.max(a) / peak))
    return {
        "snr_db": db(peak) / 2,
        "width_mm": 1000 * width,
        "static_db": db(np.max(zero[abs(R) > 0.01]) / peak),
        "far_db": db(np.max(zero[abs(R) > 0.1]) / peak),
        "moving_db": np.max(ghost),
        "bias_mm": np.max(bias),
        "loss_db": np.max(loss),
    }


def run():
    dense = []
    rows = []
    for name in "AB":
        channel = model(name)
        group = []
        for label, f, taper in patterns(channel):
            ref, w = emit(f, taper, *channel)
            group.append(
                dict(
                    design=name,
                    wave=label,
                    energy_mj=w,
                    **metrics(ref, [-1.5, -0.75, 0, 0.75, 1.5]),
                )
            )
        rows.extend(group)
        eligible = [
            x
            for x in group
            if x["energy_mj"] >= 7.99
            and x["width_mm"] <= 6
            and x["loss_db"] < 1.5
            and x["bias_mm"] <= 6
        ]
        winner = min(eligible, key=lambda x: x["moving_db"])
        print(name, winner)
        for label, f, taper in patterns(channel):
            if label in (
                "linear",
                "sine3",
                "triangle",
                "hops",
                "faster_sine",
                winner["wave"],
                "linear_0.2",
                "linear_0.4",
                "tan_0.4",
            ):
                ref, w = emit(f, taper, *channel)
                dense.append(
                    dict(
                        design=name,
                        wave=label,
                        energy_mj=w,
                        **metrics(ref, np.linspace(-1.5, 1.5, 61)),
                    )
                )
    write("results/waves.csv", rows)
    write("results/waves_dense.csv", dense)


if __name__ == "__main__":
    run()
