"""40 m one-axis comparison. Model the active LVS34 sector and horizontal alternatives."""

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

C = 1480.0
R = 40.0
EDGE = np.sin(np.deg2rad(10))
U = np.linspace(-EDGE, EDGE, 1025)
SPACING = 0.3556 * R / 30.48
REF = ("reference", 156, "high", 1, 0.0)
ROW = ("row", 12, "lake", 1, 0.0)
BANDS = {
    "lake": np.arange(360, 541, 3) * 1000,
    "high": np.linspace(530000, 1100000, 65),
    "mid": np.linspace(740000, 890000, 65),
}


def dirichlet(x, n):
    # Stable at grating lobes too.
    q = np.rint(x)
    return np.cos(np.pi * (n - 1) * q) * np.sinc(n * (x - q)) / np.sinc(x - q)


def geometry(kind, n):
    if kind == "reference":
        return 0.146 / n, 0.146 / n
    if kind == "row":
        return 0.0085, 0.008
    return 0.320 / n, 0.320 / n


def response(config, u, grid):
    kind, n, band, looks, taper = config
    pitch, w = geometry(kind, n)
    f = BANDS[band][:, None] / C
    g = grid[None, :]
    zone = np.floor((g + EDGE) * looks / (2 * EDGE)).clip(0, looks - 1)
    steer = -EDGE + (zone + 0.5) * 2 * EDGE / looks
    elem = np.sinc(f * w * (u - steer))
    x = f * (g - u) * pitch
    af = dirichlet(x, n)
    if taper:
        af += taper * 0.5 * (dirichlet(x + 1 / n, n) + dirichlet(x - 1 / n, n))
        af /= np.sqrt(1 + taper**2 / 2)
    return af * elem * np.sqrt(n * w / 0.146)


def profile(config, u, grid=U):
    return response(config, u, grid).mean(0) ** 2


def directions(looks):
    seams = np.linspace(-EDGE, EDGE, looks + 1)
    return np.unique(
        np.r_[np.linspace(-EDGE, EDGE, 35), seams[1:] - 1e-8, seams[:-1] + 1e-8]
    )


def metrics(config):
    kind, n, b, views, taper = config
    records = []
    grid = U[::2]
    local = np.arange(0, 1.401, 0.005) / R
    for u in directions(views):
        y = response(config, u, grid)
        pk = profile(config, u, np.array([u]))[0]
        # Same physical exclusion for every receiver. Triangle bound across all delays.
        far = abs(grid - u) >= C / (815000 * 0.146)
        side = np.max(abs(y[:, far].mean(0)) ** 2)
        bound = np.max(np.mean(abs(y[:, far]), axis=0) ** 2)
        # Continue the last analog look beyond the edge only to measure peak width.
        a = np.arcsin(u)
        p = profile(config, u, np.sin(a + np.r_[-local, local])).reshape(2, -1)
        bw = 0.0
        for line in p:
            under = np.flatnonzero(line < pk / 2)
            if not len(under):
                bw = np.inf
                break
            i = under[0]
            bw += 0.005 * (i - 1 + (line[i - 1] - pk / 2) / (line[i - 1] - line[i]))
        records.append([bw, pk, side / pk, bound / pk])
    m = np.array(records)
    return [
        kind,
        n,
        b,
        views,
        taper,
        m[:, 0].max() * 100,
        10 * np.log10(m[:, 1].min()),
        10 * np.log10(m[:, 2].max()),
        10 * np.log10(m[:, 3].max()),
    ]


def cases():
    yield REF
    yield ("reference", 156, "mid", 1, 0.0)
    yield ROW
    yield ("row", 38, "lake", 1, 0.0)
    for looks in (1, 3, 9):
        for n in range(5, 50):
            for t in [0.15, 0.2, 0.3, 0.4]:
                yield ("grouped", n, "lake", looks, t)
    for b in BANDS:
        for looks in [1, 3, 9]:
            for n in range(4, 81):
                yield ("grouped", n, b, looks, 0.0)
            yield ("grouped", 342, b, looks, 0.0)


def passes(m, ref):
    return m[5] <= ref[5] and m[6] >= ref[6] and m[7] <= ref[7] and m[8] <= ref[8]


def sweep():
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(metrics, cases()))
    with open("results/forward_40m.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "layout",
                "rx",
                "band",
                "looks",
                "taper",
                "worst_cm",
                "min_gain_db",
                "max_side_db",
                "delay_bound_db",
                "pass",
            ]
        )
        for m in rows:
            out.writerow([*m, int(passes(m, rows[0]))])
    for band in BANDS:
        for views in [1, 3, 9]:
            ok = [
                m
                for m in rows
                if m[0] == "grouped" and m[2:4] == [band, views] and passes(m, rows[0])
            ]
            print(band, views, sorted(ok, key=lambda m: m[1])[:1])


if __name__ == "__main__":
    sweep()
