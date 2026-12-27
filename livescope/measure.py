"""Reads blur off a LiveScope-style forward screen, the same way for real and simulated pictures.
On a flat bottom the echo from one distance is smeared along an arc, so (thickness of the bottom band) / (distance forward) = blur angle, whatever the depth.
Distances in feet. The fan's two edge lines are drawn on the real screen, so angles need no fitting. Run with python -I on downloaded frames."""
import numpy as np

RAMP = np.array([[0, 0, 0], [40, 10, 0], [95, 30, 4], [150, 52, 8], [205, 85, 15], [235, 130, 25], [250, 180, 60], [255, 225, 130], [255, 255, 230]], float)
EDGE_UP = 5.0                    # degrees above level of the fan's upper edge, read from the line on screen (see calibrate)


def level(rgb):                  # color back to 0..1 brightness level along the copper palette
    s = rgb.astype(float).sum(-1); k = RAMP.sum(1); return np.interp(s, k, np.linspace(0, 1, len(k)))


def lines(I, axis, lo, hi):      # evenly spaced faint grid lines: returns offset and spacing in pixels
    g = I.astype(float).min(-1); g = np.median(g, axis); g = g - np.median(np.stack([np.roll(g, s) for s in (-6, -5, -4, 4, 5, 6)]), 0); g = np.clip(g, 0, 12); best = (0, 0, 0)
    for p in np.arange(lo, hi, .05):
        n = np.arange(0, len(g) / p - 1); 
        for o in np.arange(0, p, 1.):
            i = np.rint(o + n * p).astype(int); i = i[i < len(g)]; v = g[i]; s = np.minimum(v, 6).mean() * np.sqrt(len(i)) if len(i) > 2 else 0
            if s > best[0]: best = (s, o, p)
    return best


def band(L, x0, px, y0, py, xs, frac=.5, half=.04):
    """L: level picture. (x0, y0) pixel of the transducer, px and py pixels per foot. Returns depth below the transducer of the band's peak and blur in degrees at each distance."""
    Z, W = [], []
    for x in xs:
        w = max(.35, half * x); a, b = int(x0 + (x - w) * px), int(x0 + (x + w) * px) + 1
        if a < 0 or b > L.shape[1]: Z.append(np.nan); W.append(np.nan); continue
        p = np.median(L[:, a:b], 1); p = np.convolve(np.pad(p, 1, 'edge'), [.25, .5, .25], 'valid'); lo_ = int(y0 + 6 * py); i = lo_ + int(p[lo_:].argmax()) if lo_ < len(p) - 3 else 0
        bg = np.percentile(p[:max(lo_, 5)], 50); h = bg + frac * (p[i] - bg)
        if i == 0 or p[i] < .25: Z.append(np.nan); W.append(np.nan); continue
        u = i
        while u > 0 and p[u] > h: u -= 1
        d = i
        while d < len(p) - 1 and p[d] > h: d += 1
        if u == 0 or d == len(p) - 1: Z.append(np.nan); W.append(np.nan); continue
        up = u + (h - p[u]) / (p[u + 1] - p[u] + 1e-9); dn = d - (h - p[d]) / (p[d - 1] - p[d] + 1e-9); Z.append((.5 * (up + dn) - y0) / py); W.append(np.degrees((dn - up) / py / x))
    return np.array(Z), np.array(W)


PB = np.arange(6, 66, 1.); DP = np.arange(-15, 15.01, .25)   # angle of the bottom below level; angle away from the bottom


def look(A, y, x):
    i = np.floor(y).astype(int); j = np.floor(x).astype(int); ok = (i >= 0) & (j >= 0) & (i < A.shape[0] - 1) & (j < A.shape[1] - 1); i = np.where(ok, i, 0); j = np.where(ok, j, 0); v = y - i; u = x - j
    return np.where(ok, (1 - v) * ((1 - u) * A[i, j] + u * A[i, j + 1]) + v * ((1 - u) * A[i + 1, j] + u * A[i + 1, j + 1]), np.nan)


def straight(frames, hide=312, least=5):
    """frames: (level picture, (px, py, x0[, y0])). Follows the bottom, then averages the smear around it by the bottom's angle. Same code for real and simulated."""
    M = np.zeros((len(PB), len(DP))); N = M * 0; Ws = [[] for _ in PB]; Pk = [[] for _ in PB]; Fl = [[] for _ in PB]
    for L, z in frames:
        px, py, x0 = z[:3]; y0 = z[3] if len(z) > 3 else py + 1; Q = L.astype(float).copy(); Q[:, :hide] = np.nan; xs = np.arange(max(4, (hide + 6 - x0) / px), (L.shape[1] - x0) / px * .97, .3); d, w = band(np.nan_to_num(Q), x0, px, y0, py, xs, .5, .015); ok = np.isfinite(d)
        if ok.sum() < 20: continue
        c = np.polyfit(xs[ok], d[ok], 4); ok &= np.abs(np.polyval(c, xs) - d) < 1.5
        if ok.sum() < 15: continue
        c = np.polyfit(xs[ok], d[ok], 4); zz = np.polyval(c, xs); p = np.degrees(np.arctan2(zz, xs)); r = np.hypot(xs, zz); a = np.radians(p[:, None] + DP); V = look(Q, y0 + r[:, None] * np.sin(a) * py, x0 + r[:, None] * np.cos(a) * px); top = np.nanmax(np.where(np.abs(DP)[None] < 2.5, V, -1), 1); loc = np.convolve(np.pad(top, 3, 'edge'), np.ones(7) / 7, 'valid')
        for k, i in enumerate(np.rint(p - PB[0]).astype(int)):
            if 0 <= i < len(PB):
                m = np.isfinite(V[k]); M[i, m] += V[k, m]; N[i, m] += 1; Pk[i].append(top[k]); Fl[i].append(top[k] - loc[k])
                if ok[k]: Ws[i].append(w[k])
    med = lambda S, f: np.array([f(s) if len(s) > least else np.nan for s in S]); return dict(map=np.where(N > least, M / np.maximum(N, 1), np.nan), total=M, count=N, w=med(Ws, np.median), peak=med(Pk, np.mean), flick=med(Fl, np.std))
