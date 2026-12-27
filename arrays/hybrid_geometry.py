"""Three 156-element strips, keeping the end points of each strip fixed."""

import numpy as np

# active length (mm), crossing (deg), pattern, layer step (mm)
DESIGNS = {
    "j146": (146, 8, "random", 2),
    "j180": (180, 8, "random", 2),
    "narrow": (180, 4, "random", 2),
    "chirp": (180, 6, "chirp", 2),
    "regular180": (180, 8, "regular", 2),
    "regular146": (146, 8, "regular", 2),
}


def layout(key):
    length, angle, pattern, gap = DESIGNS[key]
    rng = np.random.default_rng(142691)
    pitch = length / 156
    strips = []
    for layer in [-1, 0, 1]:
        step = np.full(155, pitch)
        if pattern == "random":
            # Independent bounded random increments. End points match the uniform control.
            z = rng.uniform(-1, 1, 155)
            z -= z.mean()
            step += (pitch - 0.78) * z / abs(z).max()
        if pattern == "chirp":
            z = np.linspace(-1, 1, 155)
            if layer == 0:
                z = np.cos(2 * np.pi * z)
            z = (z - z.mean()) * (1 if layer >= 0 else -1)
            step += (pitch - 0.78) * z / abs(z).max()
        u = np.r_[0.0, np.cumsum(step)] - 155 * pitch / 2
        a = np.deg2rad(-layer * angle)
        v = u * np.cos(a)
        strips.append(
            np.column_stack(
                (
                    u * np.sin(a),
                    (gap * layer - v) / np.sqrt(2),
                    (gap * layer + v) / np.sqrt(2),
                )
            )
        )
    return np.vstack(strips) * 0.001
