"""Randomized local lake sectors for the spinning sunflower, SI units."""

import numpy as np

KINDS = (
    "open",
    "mud",
    "sand",
    "gravel",
    "shoal",
    "slope",
    "dropoff",
    "rocks",
    "timber",
    "weeds",
    "surface",
    "bait",
    "wake",
)


def sector(kind, seed):
    if kind not in KINDS:
        raise ValueError(kind)
    rng = np.random.default_rng(seed)
    u = rng.uniform
    scale = {"mud": 0.0015, "gravel": 0.004, "sand": 0.0022, "open": 0.001}.get(
        kind, 0.0026
    )
    depth = {
        "open": 10,
        "shoal": 4.95,
        "surface": 5.25,
        "slope": 5.8,
        "dropoff": 5.45,
    }.get(kind, 6.18) + u(-0.17, 0.17)
    grade = u(-0.04, 0.04) if kind != "slope" else rng.choice([-1, 1]) * u(0.18, 0.32)
    cross = u(-0.025, 0.025)
    phase = u(0, 6.28)

    def bed(x, y):
        d = depth + grade * (y - 29) + cross * x + 0.05 * np.sin(1.4 * y + phase)
        if kind == "dropoff":
            d = d + 1.35 / (1 + np.exp(-5 * (y - 29)))
        return np.maximum(d, 4.72)

    # Equal approximate scatterer density to the original 52 m lake slice.
    y = u(24, 32, 47000)
    x = u(-0.23, 0.23, len(y)) * np.hypot(y, 4)
    rough = {"gravel": 0.065, "sand": 0.015, "mud": 0.01}.get(kind, 0.025)
    z = bed(x, y) + rng.normal(0, rough, len(y))
    chunks = []

    def add(x, y, z, s, label):
        a = np.column_stack((x, y, z))
        mask = (np.linalg.norm(a, axis=1) > 27.45) & (np.linalg.norm(a, axis=1) < 31.55)
        chunks.append((a[mask], rng.normal(0, s, len(a))[mask], label))

    add(x, y, z, scale * 1.18, "bed")
    if kind == "rocks":
        for _ in range(7):
            a, b, r = u(-4, 4), u(27.6, 30.7), u(0.3, 1.05)
            v = rng.normal(size=(700, 3))
            dx, dy, dz = (
                v
                / np.linalg.norm(v, axis=1)[:, None]
                * rng.normal(r, 0.03, (len(v), 1))
            ).T
            add(a + dx, b + dy, bed(a + dx, b + dy) - abs(dz), 0.0035, "rock")
    if kind in ("timber", "weeds"):
        for _ in range(5 if kind == "timber" else 90):
            a, b = u(-4, 4), u(27.6, 30.7)
            h = u(1.5, 3.5) if kind == "timber" else u(0.5, 1.9)
            dz = u(0.02, h, 300 if kind == "timber" else 35)
            x = a + u(-0.4, 0.4) * dz + rng.normal(0, 0.055, len(dz))
            y = b + u(-0.2, 0.2) * dz + rng.normal(0, 0.035, len(dz))
            add(x, y, bed(x, y) - dz, 0.002 if kind == "timber" else 0.00055, kind)
    if kind == "bait":
        a, b, c = u(-2, 2), u(28.5, 30), u(2, 4)
        x, y, z = rng.normal([a, b, c], [0.75, 0.45, 0.31], (120, 3)).T
        add(x, y, z, 0.001, "bait")
    if kind in ("surface", "wake"):
        # Positive depth, transducer 0.45 m below the mean water line.
        x = u(-6, 6, 5200)
        y = u(27.4, 31.6, len(x))
        z = -0.45 + 0.12 * np.sin(4 * y + phase + x) + rng.normal(0, 0.04, len(x))
        add(x, y, z, 0.001, "surface")
        if kind == "wake":
            add(
                u(-4, 4, 1500),
                rng.normal(u(28.5, 30), 0.5, 1500),
                u(-0.3, 1.1, 1500),
                0.002,
                "bubble",
            )
    return chunks, bed
