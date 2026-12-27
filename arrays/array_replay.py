"""Simulated channel capture and offline horizontal refocusing at 40 m."""

import argparse

import numpy as np

import adaptive as a
from flash import GRID, TIME, freq, segment_patterns


def weights(name, i, x):
    if not GRID[0] <= x <= GRID[-1]:
        raise ValueError("focus outside strip")
    _, rx = segment_patterns(name, TIME[i])
    v = np.array([np.interp(x, GRID, col) for col in rx.T])
    return v.conj() / np.linalg.norm(v)


def capture(name, seed, fish=True):
    a.configure()
    clutter, target, noise, _ = a.simulate(seed, name, rough=True, segments=True)
    field = clutter + target if fish else clutter
    shots = []

    def send(i, d, code, energy):
        raw = field[i].reshape(2, len(freq), -1)
        y, c = a.fire(raw, noise[i].reshape(len(freq), -1), d, code, energy)
        y = y.reshape(noise[i].shape)
        shots.append((y, c, np.nan if d is None else d, code, energy))
        return y @ weights(name, i, 0), c, d

    online = a.process(send)
    packet = {
        k: np.asarray(v)
        for k, v in zip(
            ("channels", "clip", "direction", "code", "energy_mJ"), zip(*shots)
        )
    }
    packet.update(
        design=name,
        rows_m=a.Z,
        frequency_Hz=freq,
        time_s=TIME,
        tx_m=[-0.04, 0.04],
        segment_centers_m=(np.arange(field.shape[-1]) - (field.shape[-1] - 1) / 2)
        * 0.12,
        rx_origin_m=1.5 * TIME + 0.04,
        tx_origin_m=1.5 * TIME - 0.04,
    )
    return packet, online


def replay(packet, focus=0.0):
    a.configure()
    for key, value in [
        ("rows_m", a.Z),
        ("frequency_Hz", freq),
        ("time_s", TIME),
        ("tx_m", [-0.04, 0.04]),
        ("rx_origin_m", 1.5 * TIME + 0.04),
        ("tx_origin_m", 1.5 * TIME - 0.04),
    ]:
        if not np.array_equal(packet[key], value):
            raise ValueError(f"Incompatible {key}")
    name = str(packet["design"])
    n = {"A": 2, "B": 3}[name]
    if packet["channels"].shape != (3, len(freq), 12, n) or not np.array_equal(
        packet["segment_centers_m"], (np.arange(n) - (n - 1) / 2) * 0.12
    ):
        raise ValueError("Incompatible array")

    def read(i, requested, code, energy):
        if packet["code"][i] != code or packet["energy_mJ"][i] != energy:
            raise ValueError("Incompatible pulse")
        d = packet["direction"][i]
        return (
            packet["channels"][i] @ weights(name, i, focus),
            packet["clip"][i],
            None if np.isnan(d) else d,
        )

    return a.process(read)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="recording.npz")
    parser.add_argument("--capture", choices=["A", "B"])
    parser.add_argument("--seed", type=int, default=410000)
    parser.add_argument("--blank", action="store_true")
    parser.add_argument("--focus", type=float, nargs="+", default=[-0.15, 0, 0.15])
    args = parser.parse_args()
    if args.capture:
        pkt, online = capture(args.capture, args.seed, not args.blank)
        with open(args.file, "xb") as f:
            np.savez(f, **pkt)
    with np.load(args.file, allow_pickle=False) as f:
        packet = dict(f)
    if args.capture:
        np.testing.assert_allclose(online, replay(packet))
    for x in args.focus:
        candidates = replay(packet, x)
        print("focus (m)", x, "first candidate range and depth (m)", candidates[0, :2])
