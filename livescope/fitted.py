"""Second look, after the blind one failed on position and thickness. Three numbers are FITTED on the practice half only: where the fan aims, the screen's dB span, and how deep echoes come from inside the mud.
The two rival designs get the same three. Everything is then scored on the held-out half. Usage: python -I fitted.py <real_summary.npz> steered|phased|old"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sim as S, compare as Q
from measure import PB, DP
from teeth import top_edge, design, fit as lsq, X
real = dict(np.load(sys.argv[1])); flip = lambda m: m[:, ::-1]
SEEDS = range(3); res = lambda y: y - design(0, 0, False) @ lsq(y, design(0, 0, False))[0]; gap = lambda a, b: np.isfinite(a) & np.isfinite(b)
def tooth(a, b): k = gap(a, b); D0 = design(0, 0, False)[k]; q = lambda y: y[k] - D0 @ np.linalg.lstsq(D0, y[k], rcond=None)[0]; return round(float(np.corrcoef(q(a), q(b))[0, 1]), 2)
EA, EB = top_edge(real['map_a']), top_edge(real['map_b']); BA, BB = top_edge(flip(real['map_a'])), top_edge(flip(real['map_b']))


def pics(kind, mid, mud, seeds=SEEDS):
    O = []
    for s in seeds:
        f = f'results/fit_{kind}_{mid}_{mud}_{s}.npy'
        if not os.path.exists(f):
            S.MID = np.radians(mid); P, A = S.lake(s, rmax=Q.RMAX - 1, slope=[.03, .05, .015][s % 3], fish=False, mud=mud); I = S.picture(S.echoes(P, A, Q.RMAX), Q.rr, Q.th) if kind == 'steered' else Q.rival(P, A, kind); np.save(f + '.tmp.npy', np.log10(I + 1e-30).astype(np.float16)); os.replace(f + '.tmp.npy', f)
        O.append(10 * np.load(f).astype(np.float32))
    return O


def level_fit(p, span):                     # brightness offset and distance gain only, from how bright the bottom is
    best = None; use = (PB > 9) & (PB < 60) & np.isfinite(real['peak_a'])
    for gain in (20, 30, 40, 50):
        off = np.percentile(p[0][Q.rr > 4], 99.5) - .7 * span
        for _ in range(3): m = Q.summary(p, off, span, gain); off += span * np.nanmean((m['peak'] - real['peak_a'])[use])
        e = np.nanmean((m['peak'] - real['peak_a'])[use] ** 2)
        if best is None or e < best[0]: best = (e, off, gain, m)
    return best


O = {}; t0 = time.time()
for kind in sys.argv[2:]:
    best = None
    for mud in (0., .08, .16, .3):
        for mid in ((72.,) if kind == 'steered' else (62.5,)):
            p = pics(kind, mid, mud)
            for span in (40, 60, 80, 100):
                e, off, gain, m = level_fit(p, span); u, d = top_edge(m['map']), top_edge(flip(m['map'])); c = np.nanmean((u - EA) ** 2) + np.nanmean((d - BA) ** 2)
                if best is None or c < best[0]: best = (c, mud, mid, span, off, gain, m, u, d)
        print(kind, 'mud', mud, 'best so far', [round(float(v), 2) for v in best[:6]], round(time.time() - t0), 's', flush=True)
    c, mud, mid, span, off, gain, *_ = best; w = lambda a, b: round(100 * float(np.nanmedian(np.abs(a / b - 1))), 1); m = Q.summary(pics(kind, mid, mud, range(10, 22)), off, span, gain); u, d = top_edge(m['map']), top_edge(flip(m['map']))   # 12 new lakes, nothing refitted
    O[kind] = dict(fitted_on_practice=dict(aim_deg=mid, mud_depth_m=mud, span_dB=span, distance_gain=gain, offset_dB=round(float(off), 1)), held_out=dict(water_side_blur_error_pct=w(u, EB), mud_side_blur_error_pct=w(d, BB), angles_compared=int(gap(u, EB).sum()), sawtooth_corr=tooth(u, EB), **Q.score(m, real, 'b')), water_side=np.round(u[::2], 2).tolist()); np.savez(f'results/fitted_{kind}.npz', **m); json.dump(O, open(f'results/fitted_{"_".join(sys.argv[2:])}.json', 'w'), indent=1); print(json.dumps(O[kind]), flush=True)
O['ceiling'] = dict(held_out=dict(water_side_blur_error_pct=w(EA, EB), mud_side_blur_error_pct=w(BA, BB), sawtooth_corr=tooth(EA, EB), **Q.score(dict(w=real['w_a'], peak=real['peak_a'], map=real['map_a']), real, 'b'))); json.dump(O, open(f'results/fitted_{"_".join(sys.argv[2:])}.json', 'w'), indent=1); print(json.dumps(O['ceiling']))
