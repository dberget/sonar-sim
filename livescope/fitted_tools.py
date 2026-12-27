"""Small helpers shared by literal.py. fitted.py keeps its own copies, so its recorded results stay as they were."""
import numpy as np
import compare as Q
from measure import PB
from teeth import top_edge, design
flip = lambda m: m[:, ::-1]


def level_fit(p, span, real):           # brightness offset and distance gain only
    best = None; use = (PB > 9) & (PB < 60) & np.isfinite(real['peak_a'])
    for gain in (20, 30, 40, 50):
        off = np.percentile(p[0][Q.rr > 4], 99.5) - .7 * span
        for _ in range(3): m = Q.summary(p, off, span, gain); off += span * np.nanmean((m['peak'] - real['peak_a'])[use])
        e = np.nanmean((m['peak'] - real['peak_a'])[use] ** 2)
        if best is None or e < best[0]: best = (e, m, off, gain)
    return best[1:]


def cost(m, r): return np.nanmean((top_edge(m) - top_edge(r)) ** 2) + np.nanmean((top_edge(flip(m)) - top_edge(flip(r))) ** 2)


def tooth(a, b): k = np.isfinite(a) & np.isfinite(b); B = design(0, 0, False)[k]; q = lambda y: y[k] - B @ np.linalg.lstsq(B, y[k], rcond=None)[0]; return round(float(np.corrcoef(q(a), q(b))[0, 1]), 2)


def marks(m, real):
    u, d, U_, D_ = top_edge(m['map']), top_edge(flip(m['map'])), top_edge(real['map_b']), top_edge(flip(real['map_b'])); w = lambda a, b: round(100 * float(np.nanmedian(np.abs(a / b - 1))), 1)
    return dict(water_side_blur_error_pct=w(u, U_), mud_side_blur_error_pct=w(d, D_), sawtooth_corr=tooth(u, U_), angles_compared=int((np.isfinite(u) & np.isfinite(U_)).sum()), **Q.score(m, real, 'b'))
