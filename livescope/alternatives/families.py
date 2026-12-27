"""Every family of layouts, each made from a few numbers. draw(family, random) gives numbers, make(family, numbers) gives a Design or None if it cannot be built."""
import math
import numpy as np
from core import Design, N, OUT, WALL, WINDOW, DEPTH, inside
PITCH = 146 / 156; FULL = PITCH * .9


def flat(name, x, u, wc, wl, use, **k): return Design(name, np.stack([x, u, np.full(N, -WINDOW), np.zeros(N), np.zeros(N), np.full(N, wc) if np.ndim(wc) == 0 else wc, np.full(N, wl) if np.ndim(wl) == 0 else wl], 1), use, None, **k)


def face(use, x, u, wc, wl):            # push points inside the usable face
    hx = (47.8 / 2 if use == 'edge' else 38.75) - WALL - wc / 2 - .05; x = np.clip(x, -hx, hx)
    if use == 'edge': return x, np.clip(u, -(78. - wl / 2), 78. - wl / 2)
    lo, hi = np.interp(x, [-38.75, 38.75], [-70., -77.]), np.interp(x, [-38.75, 20, 38.75], [69., 74., 77.]); return x, np.clip(u, lo + wl / 2, hi - wl / 2)


def relax(x, u, wc, wl, use, steps=900):  # nudge overlapping pieces apart, as little as possible
    i, j = np.triu_indices(len(x), 1); a, b = wc * 1.03 + .02, wl * 1.03 + .02
    for k in range(steps):
        dx, du = x[i] - x[j], u[i] - u[j]; bad = (np.abs(dx) < a) & (np.abs(du) < b)
        if not bad.any(): return x, u
        p, q, dx, du = i[bad], j[bad], dx[bad], du[bad]; ox, ou = a - np.abs(dx), b - np.abs(du); side = ox / a < ou / b; sx = np.where(side, ox, 0) * np.where(dx >= 0, 1, -1) * .52; su = np.where(side, 0, ou) * np.where(du >= 0, 1, -1) * .52; np.add.at(x, p, sx); np.add.at(x, q, -sx); np.add.at(u, p, su); np.add.at(u, q, -su); x, u = face(use, x, u, wc, wl)
    return None


def flower(q, use):
    i = np.arange(N) + .5; r = (i / N) ** q['p']; t = i * q['ga']; hx, hu = (21.4 if use == 'edge' else 36.2) * q['fx'], (78. if use == 'edge' else 73.) * q['fu']; return face(use, r * np.cos(t) * (hx - q['wc'] / 2), r * np.sin(t) * (hu - q['wl'] / 2), q['wc'], q['wl'])


def uneven(n, L, s, r): d = 1 + s * r.uniform(-1, 1, n - 1); u = np.r_[0, d.cumsum()]; return (u / u[-1] - .5) * L


def draw(f, r):
    c = lambda *a: a[r.integers(len(a))]; U = r.uniform
    if f in ('sunflower broad', 'sunflower edge'): return dict(wc=c(.84, 1.5, 2.5, 3.5, 4.7), wl=FULL, ga=c(2.399963, 2.399963, U(1.8, 2.9)), p=U(.35, .7), fx=U(.5, 1), fu=U(.8, 1))
    if f.startswith('curved sunflower'): return dict(wc=c(.84, 1.5, 2.5, 3.5, 4.7), wl=FULL, ga=2.399963, p=U(.4, .65), fx=U(.6, 1), R=U(55, 200), A=U(20, 68))
    if f in ('two long, one sideways broad', 'two long, one sideways edge'): return dict(s=U(3, 33) if 'broad' in f else U(3, 18), u0=U(-70, 70), wc=c(.84, 2., 3.5, 4.7), rows=c(2, 3) if 'broad' in f else c(3, 4))
    if f in ('uneven strips broad', 'uneven strips edge'): h = 36. if 'broad' in f else 21.; return dict(wc=c(.84, 2., 3.5, 4.7), L=U(140, 148) if 'broad' in f else U(140, 155), s=U(0, .95), seed=int(r.integers(1 << 30)), x=sorted(U(-h, h, 3).tolist()), cols=c(3, 3, 4, 6))
    if f in ('strips facing sideways, wired', 'strips facing sideways, separate'): return dict(roll=U(5, 30), tilt=c(22.5, 22.5, U(15, 25)), lane=U(13, 16), wc=c(2., 3.5, 4.7))
    if f == 'curved': return dict(R=U(55, 180), A=U(25, 65), cols=c(2, 3, 4, 6, 9), wc=c(.84, 2., 3.5, 4.7), gap=U(1, 14), stag=U(0, 1), use=c('broad', 'edge'), jit=c(0., U(0, 6)), seed=int(r.integers(1 << 30)))
    if f == 'X, separate': return dict(tilt=U(0, 26), lane=U(5, 15.5), wc=c(2., 3.5, 4.7), s=c(0., U(0, .9)), seed=int(r.integers(1 << 30)))
    if f == 'zigzag X, wired': return dict(K=c(2, 3, 4, 5, 6), wc=c(.84, 1.5, 2., 3.), span=U(4, 13.8), seed=int(r.integers(1 << 30)))
    if f == 'wired columns': return dict(M=c(2, 3, 4), wc=c(1.5, 2.5, 3.5, 4.7), order=int(r.integers(1 << 30)), span=U(.6, 1), jit=U(0, 1))


FAMILIES = ['sunflower broad', 'sunflower edge', 'two long, one sideways broad', 'two long, one sideways edge', 'uneven strips broad', 'uneven strips edge', 'strips facing sideways, wired', 'strips facing sideways, separate', 'curved', 'X, separate', 'zigzag X, wired', 'wired columns', 'curved sunflower broad', 'curved sunflower edge']


def xstrips(tilt, lane, wc, roll=0., du=None, dx=None):  # the LVS34's crossing strips: middle one at the window, outer two crossing at mid height
    S = np.arange(156) - 77.5; P = []
    for k, (t, r) in enumerate(((-tilt, -roll), (0, 0), (tilt, roll))):
        s = S * PITCH if du is None else du[k]; a = math.radians(t); z0 = -WINDOW if k == 1 else -(73. * abs(math.sin(a)) + WINDOW + 1.9 * math.cos(a) + .2); P.append(np.stack([np.full(156, (k - 1) * lane) + (0 if dx is None else dx[k]), s * math.cos(a), z0 - s * math.sin(a), np.full(156, t), np.full(156, r), np.full(156, wc), np.full(156, FULL)], 1))
    return np.concatenate(P)


def make(f, q):
    g = np.random.default_rng(q.get('seed', 0)); use = 'broad' if 'broad' in f else 'edge'; st = np.repeat(np.arange(3), 156); n4 = np.tile(np.arange(156) % 4, 3)
    if f.startswith('sunflower'):
        x, u = flower(q, use); z = relax(x, u, q['wc'], q['wl'], use); return None if z is None else flat(f, *z, q['wc'], q['wl'], use)
    if f.startswith('curved sunflower'):    # pieces scattered over a bulging face; kept apart at their backs, where the bulge squeezes them
        R = q['R']; A = math.radians(q['A']); hu = R * A; i = np.arange(N) + .5; r = (i / N) ** q['p']; t = i * q['ga']; hx = (21.2 if use == 'edge' else 35.8) * q['fx'] - q['wc'] / 2; x, s = r * np.cos(t) * hx, r * np.sin(t) * hu; b = q['wl'] * R / (R - DEPTH) * 1.03; i, j = np.triu_indices(N, 1); a = q['wc'] * 1.03 + .02
        for _ in range(900):
            dx, du = x[i] - x[j], s[i] - s[j]; bad = (np.abs(dx) < a) & (np.abs(du) < b)
            if not bad.any(): break
            p, o, dx, du = i[bad], j[bad], dx[bad], du[bad]; ox, ou = a - np.abs(dx), b - np.abs(du); w = ox / a < ou / b; mx = np.where(w, ox, 0) * np.where(dx >= 0, .52, -.52); mu = np.where(w, 0, ou) * np.where(du >= 0, .52, -.52); np.add.at(x, p, mx); np.add.at(x, o, -mx); np.add.at(s, p, mu); np.add.at(s, o, -mu); x, s = np.clip(x, -hx, hx), np.clip(s, -hu, hu)
        else: return None
        t = s / R; return Design(f, np.stack([x, R * np.sin(t), R * np.cos(t) - R - WINDOW - .03, np.degrees(t), 0 * t, np.full(N, q['wc']), np.full(N, q['wl'])], 1), use, None)
    if f.startswith('two long'):
        S = (np.arange(156) - 77.5) * PITCH * .985; m = 156 // q['rows']; h = (72. if use == 'broad' else 42.6); px = h / m; w = min(px * .92, .84)
        x3 = (np.tile(np.arange(m), q['rows']) - (m - 1) / 2) * px; u3 = q['u0'] + np.repeat(np.arange(q['rows']) - (q['rows'] - 1) / 2, m) * .95; keep = (np.abs(x3) > 99)
        for s in (-q['s'], q['s']): keep |= np.abs(x3 - s) < (q['wc'] + w) / 2 + .03                    # sideways pieces that would sit on a long strip move to the ends of the rows
        long_ = np.concatenate([np.stack([np.full(156, s), S], 1) for s in (-q['s'], q['s'])]); cut = np.abs(long_[:, 1] - q['u0']) < 0
        if keep.any(): k = int(keep.sum()); free = x3[~keep]; x3 = np.r_[free, np.resize(free, k)]; u3 = np.r_[u3[~keep], q['u0'] + (q['rows'] + 1) / 2 * .95 + (np.arange(k) // max(len(free) // q['rows'], 1)) * .95]
        x, u = np.r_[long_[:, 0], x3], np.r_[long_[:, 1], u3]; x, u = face(use, x, u, max(q['wc'], w), FULL); return flat(f, x, u, np.r_[np.full(312, q['wc']), np.full(156, w)], FULL, use)
    if f.startswith('uneven'):
        c, n = q['cols'], N // q['cols']; h = (36. if use == 'broad' else 21.) - q['wc'] / 2; X = np.array(q['x']) if c == 3 else np.linspace(min(q['x']), max(q['x']), c); X = np.clip(X, -h, h); x = np.repeat(X, n); u = np.concatenate([uneven(n, q['L'] - FULL, q['s'], g) for _ in range(c)]); x, u = face(use, x, u, q['wc'], FULL); return flat(f, x, u, q['wc'], FULL, use)
    if f.startswith('strips facing'): return Design(f, xstrips(q['tilt'], q['lane'], q['wc'], q['roll']), 'edge', (st * 4 + n4, n4, st) if 'wired' in f else None)
    if f == 'X, separate': return Design(f, xstrips(q['tilt'], q['lane'], q['wc'], du=[uneven(156, 145, q['s'], g) for _ in range(3)]), 'edge', None)
    if f == 'curved':
        c, n = q['cols'], N // q['cols']; A = math.radians(q['A']); a = (np.arange(n) + .5) / n * 2 - 1; P = []
        for k in range(c): t = (a + (k % 2 - .5) * q['stag'] / n) * A; P.append(np.stack([(k - (c - 1) / 2) * (q['wc'] * 1.03 + q['gap']) + g.uniform(-1, 1, n) * min(q['jit'], q['gap'] / 2), q['R'] * np.sin(t), q['R'] * np.cos(t) - q['R'] - WINDOW - .03, np.degrees(t), 0 * t, np.full(n, q['wc']), np.full(n, min(FULL, 2 * q['R'] * A / n * .96))], 1))
        return Design(f, np.concatenate(P), q['use'], None)
    if f == 'zigzag X, wired':
        K = q['K']; perm = g.permutation(K); col = perm[np.arange(156) % K]; dx = (col / (K - 1) - .5) * (min(q['span'], 13.9) - q['wc']); return Design(f, xstrips(22.5, 14.2, q['wc'], dx=[dx] * 3), 'edge', (st * 4 * K + np.tile(col, 3) * 4 + n4, n4, st * K + np.tile(col, 3)))
    if f == 'wired columns':                # broad side: three tilts, M short columns each, spread across 72 mm
        M = q['M']; n = 156 // M; T = g.permutation(np.repeat([-22.5, 0., 22.5], M)); w = 71.5 * q['span'] - q['wc']; X = np.linspace(-.5, .5, 3 * M) * w; step = w / (3 * M - 1); X = X + g.uniform(-.5, .5, 3 * M) * q['jit'] * max(0, step - q['wc'] - .3); s = (np.arange(n) - (n - 1) / 2) * PITCH; P, L, H = [], [], []
        for k, t in enumerate(T): a = math.radians(t); z0 = -WINDOW if t == 0 else -(n * PITCH / 2 * abs(math.sin(a)) + WINDOW + .1); P.append(np.stack([np.full(n, X[k]), s * math.cos(a), z0 - s * math.sin(a), np.full(n, t), 0 * s, np.full(n, q['wc']), np.full(n, FULL)], 1)); L.append(k * 4 + np.arange(n) % 4); H.append(np.arange(n) % 4)
        return Design(f, np.concatenate(P), 'broad', (np.concatenate(L), np.concatenate(H), np.repeat(np.arange(3 * M), n)))
