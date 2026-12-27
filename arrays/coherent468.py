"""Complex three-strip alignment and single-shot bearing estimation."""

import numpy as np

import ping468 as p
from live468 import INDEX, K, bank, scan


def steering(r, el, az):
    t, a = np.broadcast_arrays(
        np.deg2rad(el), np.deg2rad(az) - 2 * r * p.RPM * np.pi / (30 * p.C)
    )
    xyz = np.stack((np.cos(t) * np.sin(a), np.cos(t) * np.cos(a), np.sin(t)), -1)
    path = np.sqrt(r * r + (p.ARR**2).sum(1) - 2 * r * (xyz @ p.ARR.T)) - r
    return (np.exp(-1j * K * path) * np.exp(-0.5 * (path / (p.C * p.SIG)) ** 2)).astype(
        "F"
    )


def align(r):
    elev = np.arange(2, 10.01, 0.25)
    az = np.arange(-10, 10.01, 1.0)
    beam = steering(r, elev[None, :], az[:, None])
    taper = np.tile(np.hanning(156), 3)
    bank = (beam.conj() * taper).reshape(-1, 468).astype("F")
    v = beam.reshape(-1, 3, 156)
    match = np.exp(1j * np.angle(v[:, 1:2] * v.conj())).astype("F")
    return bank, match


def combine(x, params):
    b, match = params
    i = np.argmax(abs(b @ x))
    return (match[i] * x.reshape(3, 156)).mean(0)


def find(score):
    i = score.argmax()
    score[max(0, i - 17) : i + 18] = -1
    return i, score.argmax()


def rejector(r):
    v = steering(r, np.arange(10.5, 15.6, 0.5), 0)[:, p.MIDDLE].T
    u, s, _ = np.linalg.svd(v, full_matrices=False)
    return u[:, s > 1.0e-3 * s[0]].copy()


def clean(x, u):
    y = x.reshape(3, 156).T
    return (y - u @ (u.conj().T @ y)).T.flatten()


EL = np.arange(2, 9.51, 0.05)
AZ = np.arange(-9, 9.1, 0.5)
I, J = np.triu_indices(len(EL), 4)
keep = J - I <= 40
I, J = I[keep], J[keep]


class Fit:
    def __init__(self, r, center_only=False):
        self.center_only = center_only
        u = rejector(r)
        d = steering(r, EL[None, :], AZ[:, None])
        # Remove the nuisance subspace from the signal model as well.
        b = d.reshape(-1, 156)
        b -= (b @ u.conj()) @ u.T
        if center_only:
            d = d[:, :, p.MIDDLE]
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        self.d = d.conj().reshape(-1, d.shape[-1]).copy()
        h = d.conj() @ d.transpose(0, 2, 1)
        self.c = h[:, I, J].copy()
        self.fac = 1 / np.maximum(1 - abs(self.c) ** 2, 1e-6)
        self.u = u

    def estimate(self, x):
        x = clean(x, self.u)
        if self.center_only:
            x = x[p.MIDDLE]
        z = (self.d @ x).reshape(len(AZ), -1)
        q = abs(z) ** 2
        total = np.vdot(x, x).real
        single = q.max()
        if total <= 0 or single < total * 0.06:
            return np.array([np.nan] * 2), 0.0
        # For each bearing pair solve the two complex amplitudes analytically.
        # Prune to a neighborhood of the strongest single-look azimuth.
        center = q.max(1).argmax()
        sel = slice(max(0, center - 3), center + 4)
        score = (
            q[sel][:, J]
            + abs(z[sel][:, I] - self.c[sel] * z[sel][:, J]) ** 2 * self.fac[sel]
        )
        scores = score.max(0)
        k = scores.argmax()
        i, j = I[k], J[k]
        top = scores[k]
        variance = max((total - top) / (142 if self.center_only else 430), total * 1e-6)
        if top < 0.35 * total or top - single < max(16 * variance, 0.025 * top):
            return np.array([np.nan] * 2), 0.0
        row = sel.start + score[:, k].argmax()
        c = self.c[row, k]
        amp = abs(z[row, i] - c * z[row, j]), abs(z[row, j] - c.conjugate() * z[row, i])
        if min(amp) < 0.3 * max(amp):
            return np.array([np.nan] * 2), 0.0
        # Profile likelihood of a source at the middle angle.
        mid = (i + j) // 2
        saddle = scores[(I == mid) | (J == mid)].max()
        return EL[[i, j]], 4.342945 * (top - saddle) / variance


def selector(r, center_only=False):
    d = steering(r, np.arange(2, 9.01, 0.375)[None, :], np.arange(-8, 9, 4)[:, None])
    u = rejector(r)
    b = d.reshape(-1, 156)
    b -= (b @ u.conj()) @ u.T
    if center_only:
        d[:, :, :156] = 0
        d[:, :, 312:] = 0
    return d.reshape(-1, 468).conj().copy()


def acquire(x, rs, mat):
    score = (abs(mat @ x) ** 2).max(0) * rs**2
    return find(score)


class Processor:
    """Range-dependent phase tables are built once per rotation rate."""

    def __init__(self):
        self.blocks = bank(True)
        self.detail = []
        for start in range(10, 46, 3):
            ids = np.flatnonzero((p.RANGES >= start) & (p.RANGES < start + 3))
            r = p.RANGES[ids].mean()
            self.detail.append((ids, selector(r), Fit(r)))

    def frame(self, x):
        _, overview = scan(x, self.blocks)
        detail = {}
        for ids, mat, fit in self.detail:
            samples = x[:, INDEX[ids]]
            for i in acquire(samples, p.RANGES[ids], mat):
                detail[ids[i]] = fit.estimate(samples[:, i])
        return overview, detail
