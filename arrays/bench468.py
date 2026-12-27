"""Single-gate 468-element point and pair checks against stated scale."""

import csv

import numpy as np

from elements468 import FREQ, OUT, C, layout


def steering(arr, r, el, az, rpm):
    t, p = (
        np.deg2rad([el, az])
        if np.isscalar(el)
        else (np.deg2rad(el)[:, None], np.deg2rad(az))
    )
    x, y, z = r * np.cos(t) * np.sin(p), r * np.cos(t) * np.cos(p), r * np.sin(t)
    omega = np.pi * rpm / 30
    lr = r
    for _ in range(4):
        a = omega * (r + lr) / C
        lr = np.sqrt(
            (x * np.cos(a) - y * np.sin(a) - arr[:, 0]) ** 2
            + (y * np.cos(a) + x * np.sin(a) - arr[:, 1]) ** 2
            + (z - arr[:, 2]) ** 2
        )
    return np.exp(-2j * np.pi * (lr[..., None] - r) * FREQ / C)


def bench(r, rpm, tilt, theta=6.0, tracking="mid", tx_focus=False):
    arr = layout(tilt)
    turn = 6 * rpm * 2 * r / C
    offset = np.arange(-500, 501) * 0.002
    aim = turn / 2 if tracking == "mid" else 0.0
    steer = steering(arr, r, theta + np.rad2deg(offset / r), aim, rpm).conj()
    if tx_focus:
        drive = steering(arr, r, theta + np.rad2deg(offset / r), 0, 0).conj()

    def point(x):
        echo = steering(arr, r, theta + np.rad2deg(x / r), 0.0, rpm)
        power = abs((steer * echo).mean(1)) ** 2
        if tx_focus:
            tx = steering(arr, r, theta + np.rad2deg(x / r), 0.0, 0.0)
            power *= abs((drive * tx).mean(1)) ** 2
        return power.mean(1) * 2 ** (-0.5 * (turn / 10) ** 2)

    p = point(0)
    k = p.argmax()
    lo = hi = k
    while lo > 0 and p[lo - 1] >= p[k] / 2:
        lo -= 1
    while hi < len(p) - 1 and p[hi + 1] >= p[k] / 2:
        hi += 1
    width = (
        100 * (offset[hi] - offset[lo] + 0.002)
        if lo > 0 and hi < len(p) - 1
        else np.nan
    )

    # Two equal incoherent targets must have two peaks straddling the true midpoint.
    def dip(spacing):
        pair = point(-spacing / 2) + point(spacing / 2)
        left = pair[:501].argmax()
        right = 500 + pair[500:].argmax()
        valley = pair[left : right + 1].min()
        return 10 * np.log10(min(pair[left], pair[right]) / valley)

    return [
        r,
        rpm,
        tilt,
        turn,
        10 * np.log10(p[k]),
        offset[k] * 100,
        width,
        dip(0.3556),
        dip(0.5),
        dip(1),
        theta,
        tracking,
        int(tx_focus),
    ]


if __name__ == "__main__":
    with (OUT / "bench468.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "range_m",
                "rpm",
                "tilt_deg",
                "turn_deg",
                "peak_db",
                "bias_cm",
                "halfpower_cm",
                "dip35_56cm_db",
                "dip50cm_db",
                "dip1m_db",
                "elev_deg",
                "tracking",
                "tx_focus",
            ]
        )
        for d in (30.48, 40.0):
            for spin in [0, 5, 10, 20]:
                for tilt in [0, 8, 16]:
                    for theta, tracking, tx in [
                        (6.0, "mid", False),
                        (6.0, "tx", False),
                        (6.0, "tx", True),
                        (45.0, "tx", True),
                    ]:
                        if tilt != 8 and tracking != "mid":
                            continue
                        row = bench(d, spin, tilt, theta, tracking, tx)
                        out.writerow(
                            [round(x, 3) if not isinstance(x, str) else x for x in row]
                        )
