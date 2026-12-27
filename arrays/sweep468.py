"""Equal-range 14-inch pair and single-point sidelobe tests."""

import csv

import numpy as np

from bench468 import steering
from elements468 import FREQ, OUT, C, layout

R = 30.48
D = 0.3556
X = np.arange(-350, 351) * 0.004
U = np.tile((np.arange(156) + 0.5) / 156 - 0.5, 3)


def metrics(pair, single):
    i = pair[:351].argmax()
    j = 350 + pair[350:].argmax()
    dip = 10 * np.log10(min(pair[i], pair[j]) / pair[i : j + 1].min())
    spill = 10 * np.log10(single[abs(X) > 0.5].max() / single.max())
    return dip, 100 * (X[j] - X[i]), spill


def sweep(a, g, l, theta=6):
    arr = layout(a, g, l)
    angles = theta + np.rad2deg(X / R)
    # Static spherical phase, independently normalized per band.
    y = R * np.cos(np.deg2rad(angles))[:, None]
    z = R * np.sin(np.deg2rad(angles))[:, None]
    path = np.sqrt(arr[:, 0] ** 2 + (y - arr[:, 1]) ** 2 + (z - arr[:, 2]) ** 2)
    target = steering(
        arr, R, theta + np.rad2deg(np.array([-D / 2, D / 2, 0]) / R), 0, 0
    )
    response = []
    for k, f in enumerate(FREQ):
        beam = np.exp(2j * np.pi * (path - R) * f / C)
        basis = target[:, :, k].T
        response.append(
            np.stack([beam @ basis, beam @ (basis * np.cos(2 * np.pi * U[:, None]))])
            / 468
        )
    base, edge = np.stack(response, axis=-1)
    for tx in [None, 0, 0.4, 0.8]:
        gain = 1 if tx is None else abs(base - tx * edge) ** 2
        for rx in [0, 0.4, -0.5]:
            power = abs(base - rx * edge) ** 2 * gain
            for name, keep in [
                ("all", slice(None)),
                ("upper3", slice(2, None)),
                ("upper2", slice(3, None)),
                ("1100", slice(4, None)),
            ]:
                p = power[:, :, keep].mean(2)
                dip, sep, spill = metrics(p[:, 0] + p[:, 1], p[:, 2])
                loss = 10 * np.log10((1 + rx**2 / 2) * (1 + (tx or 0) ** 2 / 2))
                yield [
                    a,
                    g,
                    l,
                    "broad" if tx is None else tx,
                    rx,
                    name,
                    dip,
                    sep,
                    spill,
                    loss,
                ]


if __name__ == "__main__":
    with (OUT / "sweep468.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "angle_deg",
                "gap_mm",
                "length_mm",
                "tx",
                "rx",
                "bands",
                "dip_db",
                "separation_cm",
                "sidelobe_db",
                "weighting_loss_db",
            ]
        )
        for a in [0, 2, 4, 6, 8, 12, 16]:
            for g in [0.5, 2, 5, 10]:
                for l in [124, 136, 146]:
                    out.writerows(sweep(a, g, l))
