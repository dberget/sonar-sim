"""Pieces, shell check, and beam math for any layout of 468 pieces. Units here are mm and degrees in the piece tables, metres and radians inside.
Frame: u along the fan (toward the bow), x across it, z out of the window (positive = toward the water; the fan's middle looks along +z). A piece: (x, u, z), its facing as tilt along the fan and roll to the side, width across, length along.
Two ways to use the shell. 'edge': like the LVS34, window on the 161.7 x 47.8 side. 'broad': window on the 161.7 x 77.5 side, 47.8 deep; the mount would have to move."""
import json, math, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from fits import inside
C, F0, F1, N = 1480., 530e3, 1100e3, 468; OUT = json.load(open(os.path.join(HERE, '..', 'builds', 'lvs34.json')))['outline_yz_mm']; WALL, WINDOW, DEPTH = 2.5, 1.5, 8.
STEP = 250   # looks at a time: keeps graphics memory near 1 GB
dev = 'mps' if torch.backends.mps.is_available() and os.environ.get('DEV', 'mps') == 'mps' else 'cpu'; pi = math.pi


class Design:
    def __init__(self, name, p, use, lines, depth=DEPTH, note=''):
        """p: 468 x 7 (x, u, z, tilt, roll, width across, length along), mm and degrees. lines: array, which signal line each piece is on; phase: its wiring phase, or None when every piece is alone."""
        self.name, self.p, self.use, self.depth, self.note = name, np.asarray(p, float), use, depth, note; self.line, self.phase, self.strip = (None, None, None) if lines is None else lines; self.lines = N if lines is None else len(np.unique(self.line)); self.pings = 1 if lines is None else 2
        t, r = np.radians(self.p[:, 3]), np.radians(self.p[:, 4]); self.ahead = np.stack([np.sin(r) * np.cos(t), np.sin(t), np.cos(r) * np.cos(t)], 1); self.along = np.stack([-np.sin(r) * np.sin(t), np.cos(t), -np.cos(r) * np.sin(t)], 1); self.across = np.cross(self.along, self.ahead)

    def corners(self):
        q = self.p; return np.stack([q[:, :3] + a * self.along * q[:, 6:7] / 2 + c * self.across * q[:, 5:6] / 2 - d * self.depth * self.ahead for a in (-1, 1) for c in (-1, 1) for d in (0, 1)], 1)

    def fit(self):                      # smallest gap to the shell, and whether any two pieces overlap (boxes, every separating direction tried)
        k = self.corners().reshape(-1, 3); x, u, z = k.T
        if self.use == 'edge': g = inside(np.stack([u, z], 1), OUT); ok = g.min() >= WINDOW - .02 and np.abs(x).max() <= 47.8 / 2 - WALL + .01; gap = min(g.min(), 47.8 / 2 - np.abs(x).max())
        else: g = inside(np.stack([u, x - 38.75], 1), OUT); ok = g.min() >= WALL - .02 and z.max() <= -WINDOW + .01 and z.min() >= -47.8 + WALL - .01; gap = min(g.min(), -z.max(), 47.8 + z.min())
        return bool(ok), round(float(gap), 2), self.clash()

    def clash(self):
        c = self.p[:, :3] - self.ahead * self.depth / 2; h = np.stack([self.p[:, 5], self.p[:, 6], np.full(N, self.depth)], 1) / 2 - .005; A = np.stack([self.across, self.along, self.ahead], 1); r = np.linalg.norm(h, axis=1); i, j = np.triu_indices(N, 1); d = c[j] - c[i]; k = np.linalg.norm(d, axis=1) < r[i] + r[j]; i, j, d = i[k], j[k], d[k]; hit = np.ones(len(i), bool)
        for q in range(15):
            a = A[i, q] if q < 3 else A[j, q - 3] if q < 6 else np.cross(A[i, (q - 6) // 3], A[j, (q - 6) % 3]); n = np.linalg.norm(a, axis=1); a = a / np.maximum(n, 1e-9)[:, None]; s = np.abs((d * a).sum(1)) - (np.abs((A[i] * a[:, None]).sum(2)) * h[i]).sum(1) - (np.abs((A[j] * a[:, None]).sum(2)) * h[j]).sum(1); hit &= ~((s > 0) & (n > 1e-6))
        return int(hit.sum())

    def table(self): return [dict(x=round(a[0], 4), y=round(a[1], 4), z=round(a[2], 4), width=round(a[5], 4), height=round(a[6], 4), facing_tilt_deg=round(a[3], 4), facing_side_deg=round(a[4], 4), **({} if self.line is None else dict(line=int(self.line[i]), phase_deg=int(self.phase[i] * 90))), **({} if getattr(self, 'hear', None) is None else dict(listen_line=int(self.hear[i])))) for i, a in enumerate(self.p)]


def look(psi, phi): a, b = torch.as_tensor(psi), torch.as_tensor(phi); return torch.stack([torch.cos(a) * torch.sin(b), torch.sin(a) * torch.ones_like(b), torch.cos(a) * torch.cos(b)], -1)   # psi along the fan, phi = roll to the side around the fan's long axis, so a straight strip's blind direction is exactly phi


class Model:
    """What each signal line records from a speck at P (metres), at each pitch. Piece by piece; a piece's own loudness follows its area and its own beam. Phases are measured from the unit's middle, so pictures line up at the same distance."""
    def __init__(self, d, f, dv=None, pos_err=None):
        self.dv = dv or dev; self.ft = torch.float32 if self.dv == 'mps' else torch.float64; t = lambda a: torch.tensor(np.asarray(a), dtype=self.ft, device=self.dv); self.d = d; self.f = t(f); self.e = t(d.p[:, :3] / 1e3); self.al, self.ac, self.ah = t(d.along), t(d.across), t(d.ahead); self.wl, self.wc = t(d.p[:, 6] / 1e3), t(d.p[:, 5] / 1e3); self.amp = (self.wl * self.wc).sqrt() / math.sqrt(.94e-3 * 4.7e-3)
        if d.line is not None:
            u, self.li = np.unique(d.line, return_inverse=True); self.nl = len(u); self.li = torch.tensor(self.li, device=self.dv); cnt = torch.zeros(self.nl, device=self.dv, dtype=self.ft).index_add_(0, self.li, torch.ones(N, device=self.dv, dtype=self.ft)); self.norm = cnt.sqrt(); ph = t(d.phase) * pi / 2; self.ph = torch.stack([torch.polar(torch.ones_like(ph), s * ph) for s in (1, -1)])

    def pieces(self, P, c=C):           # points x pieces x pitches
        P = P.to(self.dv, self.ft); r = P.norm(dim=1); v = P[:, None] - self.e[None]; d = v.norm(dim=2); x = ((self.e ** 2).sum(1)[None] - 2 * P @ self.e.T) / (d + r[:, None]); sa, sc, fr = (v * self.al).sum(2) / d, (v * self.ac).sum(2) / d, (v * self.ah).sum(2) / d; f = self.f; g = torch.sinc(sa[..., None] * self.wl[None, :, None] * f / c) * torch.sinc(sc[..., None] * self.wc[None, :, None] * f / c) * (fr > 0)[..., None] * self.amp[None, :, None] * (r[:, None] / d)[..., None]; return torch.polar(g.abs(), -2 * pi * f * x[..., None] / c + pi * (g < 0))

    def lines(self, P, c=C, err=None):  # points x lines(x pings) x pitches, two-way, energy scaled so equal watts compare fairly
        h = self.pieces(P, c); lam = c / self.f
        if err is not None: h = h * err[None, :, None]
        if self.d.line is None:         # one wide ping: the pieces share the power, so each direction gets the average of the pieces' own beams: power x area x beam^2 / wavelength^2
            return h * h.abs().pow(2).mean(1).sqrt()[:, None] / lam
        rows = [];
        if getattr(self.d, 'hear', None) is not None:      # mixed use: one way of sending, another of listening
            q = torch.tensor(self.d.hear, device=self.dv); nq = int(q.max()) + 1; cnt = torch.zeros(nq, device=self.dv, dtype=self.ft).index_add_(0, q, torch.ones(N, device=self.dv, dtype=self.ft)).sqrt(); R = h if nq == N else torch.zeros(len(h), nq, len(self.f), dtype=h.dtype, device=self.dv).index_add_(1, q, h) / cnt[None, :, None]
            if self.d.wide: return R * h.abs().pow(2).mean(1).sqrt()[:, None] / lam
            return torch.cat([R * ((h * self.ph[s][None, :, None]).sum(1) / math.sqrt(N) / lam / math.sqrt(2))[:, None] for s in (0, 1)], 1)
        for s in (0, 1):                # sides in turn, half the energy each; every piece sends through its wiring, then listens through it
            T = (h * self.ph[s][None, :, None]).sum(1) / math.sqrt(N) / lam / math.sqrt(2); R = torch.zeros(len(h), self.nl, len(self.f), dtype=h.dtype, device=self.dv).index_add_(1, self.li, h) / self.norm[None, :, None]; rows.append(R * T[:, None])
        return torch.cat(rows, 1)


def band(n): f = np.linspace(F0, F1, n); return f


PSI, PHI, RNG = (-60, -40, -20, -5, 10, 30, 50), (0, 6), (30.48, 3.048)


def width(x, v):                        # half-loudness width around the peak nearest 0
    k = int(np.abs(x).argmin()); k = max(range(max(0, k - 8), min(len(x), k + 9)), key=lambda i: v[i]); h = v[k] / math.sqrt(2); a = k
    while a > 0 and v[a] > h: a -= 1
    b = k
    while b < len(v) - 1 and v[b] > h: b += 1
    return float(x[b] - x[a])


def judge(d, nf=39, dps=.3, dph=1., dv=None, full=False, psis=PSI, rngs=RNG):
    m = Model(d, band(nf), dv); rad = lambda a: torch.deg2rad(torch.as_tensor(np.asarray(a, float))); nt = 2 ** math.ceil(math.log2(2.5 * nf)); R = []; gp, gf = np.meshgrid(np.arange(-67.5, 67.6, dps), np.arange(-12, 12.1, dph), indexing='ij'); gp, gf = gp.ravel(), gf.ravel()
    def against(Y, En, P):              # normalized match of every look with every target, best moment within the sweep
        o = []
        for i in range(0, len(P), STEP):
            W = m.lines(P[i:i + STEP]); e = W.abs().pow(2).sum((1, 2)).sqrt(); z = torch.einsum('tcf,gcf->gtf', Y.conj(), W); p = torch.zeros(*z.shape[:2], nt, dtype=z.dtype, device=z.device); p[..., :z.shape[2]] = z; o.append(((torch.fft.fft(p, dim=2).abs().amax(2)) / (e[:, None] * En[None] + 1e-12)).cpu())
        return torch.cat(o).numpy()
    for r in rngs:
        T = [(a, b) for a in psis for b in PHI]; tp, tf = map(np.array, zip(*T)); Pt = r * look(rad(tp), rad(tf)); Y = m.lines(Pt); En = Y.abs().pow(2).sum((1, 2)).sqrt(); G = against(Y, En, r * look(rad(gp), rad(gf))); x = np.arange(-4, 4.001, .04); y = np.r_[np.arange(-25, -6, .5), np.arange(-6, 6, .1), np.arange(6, 25.1, .5)]
        for k, (a, b) in enumerate(T):
            u = against(Y[k:k + 1], En[k:k + 1], r * look(rad(a + x), rad(np.full(len(x), b))))[:, 0]; s = against(Y[k:k + 1], En[k:k + 1], r * look(rad(np.full(len(y), a)), rad(b + y)))[:, 0]; ud, lr = width(x, u), min(width(y, s), 24.); far = (np.abs(gp - a) > 1.6 * ud + .3) | (np.abs(gf - b) > 1.6 * lr + .3); g = G[far, k]; R.append(dict(r=r, psi=a, phi=b, updown=ud, leftright=lr, ghost=20 * math.log10(g.max() + 1e-9), haze=10 * math.log10((g ** 2).mean() + 1e-12), strength=20 * math.log10(float(En[k]) / math.sqrt(nf) + 1e-12)))
    cp, cf = np.meshgrid(np.arange(-67, 67.1, 2), np.arange(-10, 10.1, 2), indexing='ij'); S = 20 * np.log10(np.concatenate([m.lines(30.48 * look(rad(q), rad(w))).abs().pow(2).sum((1, 2)).sqrt().cpu().numpy() for q, w in zip(np.array_split(cp.ravel(), 12), np.array_split(cf.ravel(), 12))]) / math.sqrt(nf) + 1e-12)
    M = lambda k, q=lambda w: True: float(np.mean([w[k] for w in R if q(w)])); out = dict(updown=2 ** float(np.mean([math.log2(w['updown']) for w in R])), leftright=2 ** float(np.mean([math.log2(w['leftright']) for w in R])), ghost=M('ghost'), worst_ghost=max(w['ghost'] for w in R), haze=M('haze'), strength=M('strength', lambda w: w['r'] > 10), cover=S, lines=d.lines, pings=d.pings)
    if full: out['rows'] = R
    return out


def points(j, b): cov = lambda q: 100 * float((q['cover'] >= np.median(b['cover']) - 10).mean()); return math.log2(b['updown'] / j['updown']) + .5 * math.log2(b['leftright'] / j['leftright']) + (b['ghost'] - j['ghost']) / 6 + .5 * (b['haze'] - j['haze']) / 6 + (j['strength'] - b['strength']) / 6 - max(0., cov(b) - cov(j)) / 10, cov(j)


def mixed(d, hear, wide, name):        # same layout as a wired design, but listening on the lines in 'hear' (a line number per piece)
    e = Design(name, d.p, d.use, (d.line, d.phase, d.strip), d.depth); e.hear, e.wide = np.unique(hear, return_inverse=True)[1], wide; e.lines, e.pings = int(e.hear.max()) + 1, 1 if wide else 2; return e


def lvs34(wired=True):
    B = json.load(open(os.path.join(HERE, '..', 'builds', 'lvs34.json')))['elements']; p = [[e['pos'][0], e['pos'][1], e['pos'][2], math.degrees(math.atan2(e['ahead'][1], e['ahead'][2])), 0, e['size_across'], e['size_along']] for e in B]; s = np.array(['ABC'.index(e['array']) for e in B]); ph = np.array([e['index'] % 4 for e in B]); return Design('LVS34 as wired' if wired else 'LVS34 pieces, all separate', p, 'edge', (s * 4 + ph, ph, s) if wired else None)
