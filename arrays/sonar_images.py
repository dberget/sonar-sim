"""Image formation and full-window visible-pair scoring. Truth enters only in scoring."""

import csv

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter

from lake_sweep import IMAGE_OUT
from sonar_frames import DRAWS, EL, KINDS, SEEDS, p, path, rs


def deblur(image):
    # Richardson-Lucy with approximate vertical intensity PSF, 0.24 deg sigma.
    def blur(a):
        return gaussian_filter1d(a, 4.8, axis=0, truncate=2.5)

    out = image.copy()
    for _ in range(5):
        out *= blur(image / np.maximum(blur(out), 1e-25))
    return out


def align(now, prior):
    # Estimate a translation from the strongest mutually supported cue.
    for a in now:
        cost = (
            ((prior[:, 0] - a[0]) / 3.5) ** 2
            + ((prior[:, 1] - a[1]) / 0.5) ** 2
            + ((prior[:, 2] - 4 - a[2]) / 2) ** 2
        )
        for k in np.argsort(cost):
            if cost[k] < 1.5:
                dy, dx = round((a[1] - prior[k, 1]) / 0.05), int(a[0] - prior[k, 0])
                return np.clip(dy, -2, 2), np.clip(dx, -2, 2)
    return 0, 0


def fusion(x, y, shift):
    dy, dx = shift
    z = np.roll(y, (dy, dx), axis=(0, 1))
    if dy > 0:
        z[:dy] = x[:dy]
    if dy < 0:
        z[dy:] = x[dy:]
    if dx > 0:
        z[:, :dx] = x[:, :dx]
    if dx < 0:
        z[:, dx:] = x[:, dx:]
    return np.sqrt(x * z)


def grouped_profile(left, right, u, v, r):
    # Display-only spatial grouping. Equal weights give the angular midpoint.
    center = (left * np.sqrt(u) + right * np.sqrt(v)) / (np.sqrt(u) + np.sqrt(v))
    width = np.rad2deg(0.063 / r)
    return np.exp(-0.5 * ((EL - center) / width) ** 2)


def reconstruct(image, params, guard, previous=None, shift=(0, 0), group_m=0):
    # Parametric sparse restoration with residual context. No fixed target spacing.
    out = image.copy()
    for row in params:
        i, e, az, left, right, u, v, score, ok = row
        if not np.isfinite(score) or (guard and not ok):
            continue
        if previous is not None:
            dy, dx = shift
            mask = (
                (abs(previous[:, 0] + dx - i) < 3.5)
                & (abs(previous[:, 1] + dy * 0.05 - e) < 0.5)
                & (abs(previous[:, 2] - 4 - az) < 2)
            )
            support = previous[mask & (previous[:, 8] == 1)]
            for old in support:
                if abs((old[4] - old[3]) - (right - left)) < 0.22:
                    left, right = 0.65 * np.array([left, right]) + 0.35 * (
                        old[3:5] + dy * 0.05
                    )
                    break
        j = int(i)
        lo, hi = max(j - 7, 0), min(j + 8, len(rs))
        tile = out[:, lo:hi]
        peak = tile.max()
        profile = u * np.exp(-0.5 * ((EL - left) / 0.107) ** 2) + v * np.exp(
            -0.5 * ((EL - right) / 0.107) ** 2
        )
        grouped = 0 < np.deg2rad(right - left) * rs[j] <= group_m and min(u, v) > 0
        if grouped:
            profile = grouped_profile(left, right, u, v, rs[j])
        if profile.max() < 1e-25:
            continue
        rr = np.arange(lo, hi) - i
        envelope = np.exp(-0.5 * (rr / (2.45 if grouped else 1.55)) ** 2)
        window = (
            np.exp(-0.5 * (rr / 3.2) ** 2)[None, :]
            * np.exp(-0.5 * ((EL - e) / 1.05) ** 4)[:, None]
        )
        alpha = min(0.98, 0.82 + 0.16 * score / 30) if guard else 0.98
        tile *= 1 - alpha * window
        tile += alpha * peak * profile[:, None] / profile.max() * envelope
    return out


def gated(mixed, now, alt, shift, group_m=0):
    # Suppress isolated texture in the background while preserving diffuse returns.
    # Restore using the prior only if a current cue supports its location.
    dy, dx = shift
    rows = now.copy()
    for row in rows:
        if row[8] == 1:
            continue
        i, e, az = row[:3]
        for prev in alt[alt[:, 8] == 1]:
            if (
                abs(prev[0] + dx - i) < 2.6
                and abs(prev[1] + dy * 0.05 - e) < 0.38
                and abs(prev[2] - 4 - az) < 1.65
            ):
                row[:] = prev
                row[0] = i
                row[1] += dy * 0.05
                row[2] -= 4
                row[3:5] += dy * 0.05
                break
    base = gaussian_filter1d(mixed, 6, axis=0)
    sharp = deblur(mixed)
    image = reconstruct(sharp, rows, True, alt, shift, group_m)
    gain = np.zeros(len(rs))
    for row in rows[rows[:, 8] == 1]:
        gain = np.maximum(
            gain, np.exp(-0.5 * ((np.arange(len(rs)) - row[0]) / 3.5) ** 2)
        )
    return image * gain + base * (1 - gain)


def display_peak(image):
    return max(float(image.max()), float(np.median(image)) * 125)


def methods(im, params, before):
    x, a, b = im
    now, old, alt = params
    aa = align(now, old)
    ab = align(now, alt)
    temporal = fusion(x, a, aa)
    mixed = fusion(x, b, ab)
    yield "overview", before
    yield "adaptive", x
    yield "RL", deblur(x)
    yield "temporal", temporal
    yield "frequency", mixed
    yield "sparse", reconstruct(x, now, False)
    yield "confidence", reconstruct(x, now, True)
    yield "AA_combined", reconstruct(deblur(temporal), now, True, old, aa)
    yield "AB_combined", reconstruct(deblur(mixed), now, True, alt, ab)

    yield "gated_AB", gated(mixed, now, alt, ab)
    yield "gated_AA", gated(temporal, now, old, aa)


def pairs(im, noise_floor=True):
    # 2D maxima above display threshold, within two range pixels of each other.
    floor = (display_peak(im) if noise_floor else im.max()) * 10 ** (-12 / 10)
    y, x = np.nonzero((im == maximum_filter(im, (5, 5))) & (im > floor))
    if len(y) < 2:
        return np.empty((0, 3))
    l, r = np.where(
        (abs(x[:, None] - x) <= 2)
        & (y[None, :] - y[:, None] >= 7)
        & (y[None, :] - y[:, None] <= 26)
    )
    found = []
    for i, j in zip(l, r):
        k = (x[i] + x[j]) // 2
        sep = np.deg2rad(EL[y[j]] - EL[y[i]]) * rs[k]
        if not 0.2 < sep < 0.6:
            continue
        line = im[y[i] : y[j] + 1, k]
        if min(line[0], line[-1]) >= max(floor, 10**0.3 * line.min()):
            found.append([rs[k], EL[y[i]], EL[y[j]]])
    return np.array(found).reshape(-1, 3)


def score(image, r, e, noise_floor=True):
    a = pairs(image, noise_floor)
    distance = np.deg2rad(a[:, 1:] - e) * r
    hit = (
        (abs(a[:, 0] - r) < 0.1)
        & (abs(distance[:, 1] - distance[:, 0] - p.D) < 0.07)
        & (abs(distance[:, 0] + p.D / 2) < 0.1)
        & (abs(distance[:, 1] - p.D / 2) < 0.1)
    )
    return int(hit.any()), len(a)


def load(kind, seed):
    data = []
    for mode in ("now", "A", "B"):
        with np.load(path(kind, seed, mode)) as file:
            data.append(dict(file))
    for d in data[1:]:
        np.testing.assert_equal(d["cases"][:, :3], data[0]["cases"][:, :3])
    np.testing.assert_equal(data[1]["cases"], data[2]["cases"])
    return data


def render(data, n):
    return dict(
        methods(
            [d["images"][n] for d in data],
            [d["params"][n] for d in data],
            data[0]["before"][n],
        )
    )


def run(start=0, step=1):
    with (IMAGE_OUT / f"visible_trials_{start}.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(["kind", "seed", "draw", "count", "ts", "method", "hit", "pairs"])
        for k, kind in enumerate(KINDS):
            if k % step != start:
                continue
            for seed in range(96000 + 100 * k, 96000 + 100 * k + SEEDS):
                data = load(kind, seed)
                assert len(data[0]["cases"]) == DRAWS * 5
                for n, (j, count, ts, r, az, el) in enumerate(data[0]["cases"]):
                    for mode, image in render(data, n).items():
                        w.writerow(
                            [
                                kind,
                                seed,
                                int(j),
                                int(count),
                                int(ts),
                                mode,
                                *score(image, r, el),
                            ]
                        )
                        if mode == "AB_combined":
                            w.writerow(
                                [
                                    kind,
                                    seed,
                                    int(j),
                                    int(count),
                                    int(ts),
                                    "peak_only_AB",
                                    *score(image, r, el, False),
                                ]
                            )
            file.flush()
            print(kind, flush=True)


if __name__ == "__main__":
    import sys

    run(*map(int, sys.argv[1:]))
