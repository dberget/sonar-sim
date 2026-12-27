"""Joint bearing search on arbitrary planar receive locations."""

import numpy as np

import ping468 as p
from coherent468 import AZ, EL, I, J
from live468 import K


def wave(arr, r, el, az):
    t, a = np.broadcast_arrays(
        np.deg2rad(el), np.deg2rad(az) - 2 * r * p.RPM * np.pi / (30 * p.C)
    )
    xyz = np.stack((np.cos(t) * np.sin(a), np.cos(t) * np.cos(a), np.sin(t)), -1)
    path = np.sqrt(r * r + (arr**2).sum(1) - 2 * r * (xyz @ arr.T)) - r
    return (np.exp(-1j * K * path) * np.exp(-0.5 * (path / (p.C * p.SIG)) ** 2)).astype(
        "F"
    )


def whiten(arr, r, band=None):
    # Regularized covariance for a layer of diffuse off-sector interference.
    t = np.arange(10.45, 13.51, 0.35) if band is None else np.asarray(band)
    az = np.arange(-28, 28.01, 0.4)
    b = wave(arr, r, t[:, None], az[None, :])
    b *= np.sinc(0.0035 * p.F / p.C * np.sin(np.deg2rad(az)))[None, :, None] ** 2
    b = b.reshape(-1, len(arr))
    v, u = np.linalg.eigh((b.T @ b.conj()) / len(b))
    return ((u / np.sqrt(np.maximum(v, 0) + 0.0003)) @ u.conj().T).astype("F")


class SunFit:
    def __init__(self, rs, arr, band=None):
        self.rs = rs
        r = rs.mean()
        self.w = whiten(arr, r, band)
        d = wave(arr, r, EL[None, :], AZ[:, None])
        d = (d.reshape(-1, len(arr)) @ self.w.T).reshape(d.shape)
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        self.d = d.conj().reshape(-1, len(arr)).copy()
        self.mat = d[::2, ::7].reshape(-1, len(arr)).conj() @ self.w
        h = d.conj() @ d.transpose(0, 2, 1)
        self.c = h[:, I, J].copy()
        self.fac = 1 / np.maximum(1 - abs(self.c) ** 2, 1e-6)

    def focus(self, x):
        return x

    def run(self, x):
        x = self.focus(x)
        # Keep the dominant return, then search for angularly distinct
        # echoes in its neighborhood after removing its spatial signature.
        beams = self.mat @ x
        peak = (abs(beams).max(0) * self.rs).argmax()
        idx = np.arange(max(0, peak - 18), min(len(self.rs), peak + 19))
        target = self.w @ x[:, peak]
        ray = target.conj() @ self.w
        amp = (ray @ x[:, idx]) / max(1.0e-20, np.vdot(target, target).real)
        beams[:, idx] -= beams[:, peak, None] * amp
        score = abs(beams).max(0) * self.rs
        score[abs(np.arange(len(score)) - peak) < 4] = 0
        picks = [peak]
        for _ in range(2):
            i = score.argmax()
            if score[i] == 0:
                break
            picks.append(i)
            score[max(0, i - 5) : i + 6] = 0
        signals = []
        for i in picks:
            y = x[:, max(i - 2, 0) : i + 3].mean(1)
            if i != peak and abs(i - peak) <= 18:
                y -= x[:, peak] * (
                    (ray @ y) / max(1.0e-20, np.vdot(target, target).real)
                )
            signals.append(y)
        # A single pass over the steering dictionary serves all candidates.
        ys = self.w @ np.column_stack(signals)
        zs = self.d @ ys
        for k, i in enumerate(picks):
            z = zs[:, k].reshape(len(AZ), -1)
            self.primary = np.unravel_index(abs(z).argmax(), z.shape)
            self.pair_az = None
            yield i, *self.solve(ys[:, k], z)

    def estimate(self, x):
        x = self.w @ x
        z = (self.d @ x).reshape(len(AZ), -1)
        return self.solve(x, z)

    def solve(self, x, z):
        q = abs(z) ** 2
        total = np.vdot(x, x).real
        single = q.max()
        none = (np.array([np.nan] * 2), 0.0)
        if total <= 0 or single < total * 0.06:
            return none
        center = q.max(1).argmax()
        sel = slice(max(0, center - 3), center + 4)
        score = (
            q[sel][:, J]
            + abs(z[sel][:, I] - self.c[sel] * z[sel][:, J]) ** 2 * self.fac[sel]
        )
        row, k = np.unravel_index(score.argmax(), score.shape)
        row += sel.start
        if score.max() < 0.28 * total:
            return none
        i, j = I[k], J[k]
        e = np.arange(max(0, i - 6), min(len(EL), i + 7))
        f = np.arange(max(0, j - 6), min(len(EL), j + 7))
        a = np.arange(max(0, row - 3), min(len(AZ), row + 4))
        l = (a[:, None] * len(EL) + e).ravel()
        r = (a[:, None] * len(EL) + f).ravel()
        c = self.d[l] @ self.d[r].conj().T
        y = z.ravel()
        pair = abs(y[r]) ** 2 + abs(y[l, None] - c * y[r]) ** 2 / np.maximum(
            1 - abs(c) ** 2, 1e-6
        )
        pair[
            (np.abs(l[:, None] // len(EL) - r // len(EL)) > 3)
            | (r % len(EL) - l[:, None] % len(EL) < 4)
        ] = -1
        k1, k2 = np.unravel_index(pair.argmax(), pair.shape)
        top = pair[k1, k2]
        variance = max((total - top) / (len(x) - 38), total * 1e-6)
        if top < 0.42 * total or top - single < max(16 * variance, 0.03 * top):
            return none
        corr = c[k1, k2]
        v, w = y[l[k1]], y[r[k2]]
        amp = abs(v - corr * w), abs(w - corr.conjugate() * v)
        if min(amp) < 0.3 * max(amp):
            return none
        i, j = l[k1] % len(EL), r[k2] % len(EL)
        mid = (i + j) // 2
        saddle = score[:, (I == mid) | (J == mid)].max()
        pos = self.refine(x, l[k1], r[k2])
        if pos is None:
            return none
        return pos, 4.342945 * (top - saddle) / variance

    def refine(self, x, l, r):
        # Variable projection. Remove the amplitude directions from the Jacobian.
        n = len(EL)
        ix = np.array([l, r])
        coef = ix // n
        angles = np.array([l % n, r % n], float)
        grid = self.d.reshape(len(AZ), n, -1)
        u = np.column_stack([coef, angles])
        for _ in range(3):
            a, b = np.clip(u, [1, 1], [len(AZ) - 2, n - 2]).T
            i = np.rint(a).astype(int)
            j = np.rint(b).astype(int)
            da = a - i
            db = b - j
            d = grid[i, j].conj()
            ga = 0.5 * (grid[i + 1, j] - grid[i - 1, j]).conj()
            gb = 0.5 * (grid[i, j + 1] - grid[i, j - 1]).conj()
            aa = (grid[i + 1, j] + grid[i - 1, j]).conj() - 2 * d
            bb = (grid[i, j + 1] + grid[i, j - 1]).conj() - 2 * d
            d += (
                da[:, None] * ga
                + db[:, None] * gb
                + 0.5 * (aa * da[:, None] ** 2 + bb * db[:, None] ** 2)
            )
            ga += aa * da[:, None]
            gb += bb * db[:, None]
            inv = np.linalg.solve(d.conj() @ d.T + np.eye(2) * 1e-6, d.conj())
            w = inv @ x
            jac = np.stack((ga, gb), 1).reshape(4, -1) * np.repeat(w, 2)[:, None]
            jac -= (inv @ jac.T).T @ d
            step = np.linalg.solve(
                (jac.conj() @ jac.T).real + 0.00001 * np.vdot(x, x).real * np.eye(4),
                (jac.conj() @ (x - w @ d)).real,
            )
            u += np.clip(step.reshape(2, 2), [-0.9, -1.6], [0.9, 1.6])
        if abs(u[0, 0] - u[1, 0]) > 3.5 or min(abs(w)) < 0.32 * max(abs(w)):
            return None
        self.pair_az = AZ[0] + 0.5 * u[:, 0].mean()
        return EL[0] + 0.05 * u[:, 1]
