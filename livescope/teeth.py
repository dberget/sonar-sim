"""Does the real picture's blur reset at regular angles, as three crossed frequency-steered arrays must? Reads only the water side of the bottom band, where mud cannot fatten it.
The sawtooth's spacing and position are left free and searched on one half of the clip, then tested on the other half. Compared with smooth curves, which is what a fully phased unit gives.
Usage: python -I teeth.py <folder with pane pngs> <calibration json>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from measure import level, straight, PB, DP
X = np.arange(12, 62)


def top_edge(m, drop=.15):
    o = np.full(len(m), np.nan)
    for k, v in enumerate(m):
        s = v[::-1]; w = np.where(np.abs(DP) < 3, s, np.nan)
        if not np.isfinite(w).any(): continue
        c = np.nanargmax(w); q = s[c:]; t = s[c] - drop; b = np.nonzero(~(q > t))[0]
        if len(b) and np.isfinite(q[b[0]]): i = b[0]; o[k] = (i - 1 + (q[i - 1] - t) / (q[i - 1] - q[i])) * .25
    return np.interp(X, PB[np.isfinite(o)], o[np.isfinite(o)], left=np.nan, right=np.nan) if np.isfinite(o).sum() > 5 else np.full(len(X), np.nan)


def design(gap, at, tooth=True):      # columns: level, slope, curve, and the sawtooth: 1 just below a seam falling to 0 at the next
    c = [np.ones(len(X)), (X - 36.) / 25, ((X - 36.) / 25) ** 2]
    if tooth: c.append(1 - ((X - at) % gap) / gap)
    return np.stack(c, 1)


def fit(y, A): b = np.linalg.lstsq(A, y, rcond=None)[0]; return b, float(((y - A @ b) ** 2).sum())


def search(y, gaps=np.arange(12, 36.1, .5)):
    best = min(((fit(y, design(g, a)), g, a) for g in gaps for a in np.arange(12, 12 + g, .5)), key=lambda t: t[0][1] if t[0][0][3] > 0 else 9e9); (b, e), g, a = best; return g, a, b, 1 - e / fit(y, design(0, 0, False))[1]


if __name__ == '__main__':
    F = [(int(f[1:]) // 15, (level(np.asarray(Image.open(f'{sys.argv[1]}/{f}.png').convert('RGB')))[:318], (c[3], c[5], c[2], c[4]))) for f, c in json.load(open(sys.argv[2])) if c and c[0] > 1.4 and abs(c[7] - 5.25) < .6]
    blocks = sorted({b for b, _ in F}); B = {b: straight([q for c, q in F if c == b]) for b in blocks}
    def E(bs): M, N = sum(B[b]['total'] for b in bs), sum(B[b]['count'] for b in bs); return top_edge(np.where(N > 5, M / np.maximum(N, 1), np.nan))
    a, h = E([b for b in blocks if b % 2 == 0]), E([b for b in blocks if b % 2]); O = {}
    ga, aa, ba, ra = search(a); gh, ah, _, rh = search(h); O['practice_half'] = dict(spacing_deg=float(ga), seam_at_deg=[float(v) for v in np.arange(aa, 62, ga)], share_of_leftover_explained=round(ra, 2)); O['held_out_half'] = dict(spacing_deg=float(gh), seam_at_deg=[float(v) for v in np.arange(ah, 62, gh)], share_of_leftover_explained=round(rh, 2))
    # held-out test: position from the practice half at the predicted 22.5 spacing, then scored on the held-out half against the smooth curve
    pos = min(np.arange(12, 34.5, .5), key=lambda p: fit(a, design(22.5, p))[1] if fit(a, design(22.5, p))[0][3] > 0 else 9e9); s = design(22.5, pos)[:, 3]; res = lambda y: y - design(0, 0, False) @ fit(y, design(0, 0, False))[0]; O['test'] = dict(position_fitted_on_practice=float(pos), correlation_on_held_out=round(float(np.corrcoef(res(h), res(s))[0, 1]), 2), correlation_at_the_blind_position_17_5=round(float(np.corrcoef(res(h), res(design(22.5, 17.5)[:, 3]))[0, 1]), 2))
    null = [np.corrcoef(res(np.roll(h, k)), res(s))[0, 1] for k in range(6, len(h) - 5)]; O['test']['share_of_shifted_copies_that_do_as_well'] = round(float(np.mean(np.array(null) >= O['test']['correlation_on_held_out'])), 3)
    rng = np.random.default_rng(0); G = []
    for _ in range(200):
        bs = list(rng.choice(blocks, len(blocks))); y = E(bs); g, p, *_ = search(y, np.arange(16, 32.1, .5)); G.append((g, 27 + (p - 27 + g / 2) % g - g / 2))
    G = np.array(G); O['resampled_200_times'] = dict(spacing_middle_90pct=[float(v) for v in np.percentile(G[:, 0], [5, 50, 95])], seam_nearest_27_middle_90pct=[float(v) for v in np.percentile(G[:, 1], [5, 50, 95])])
    O['water_side_blur_deg'] = dict(angle=X[::2].tolist(), practice=np.round(a[::2], 2).tolist(), held_out=np.round(h[::2], 2).tolist())
    for k in ('steered', 'phased', 'old'):
        f = f'results/read_{k}.npz'
        if os.path.exists(f): O.setdefault('simulated', {})[k] = np.round(top_edge(np.load(f)['map'])[:29:2], 2).tolist()
    json.dump(O, open('results/teeth.json', 'w'), indent=1); print(json.dumps(O))
