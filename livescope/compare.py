"""Draws simulated pings on a screen with the real one's scale, reads them with the same code as the real frames, and scores the match.
Display settings (brightness offset, dB span, distance gain) are FITTED on the practice half of the real clip, using only how bright the bottom is and how much it flickers.
Blur, seams and the smear map are NOT fitted: they are compared on the held-out half. Usage: python -I compare.py <real_summary.npz> (made by real_map.py from the clip, kept out of the repo)"""
import json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sim as S, unit as U
from measure import band, straight, PB, DP
FT = .3048; RMAX = 46.; DEP = 12.6 * FT; H, W = 318, 1256
ZOOMS = [(14.3, 17.4, 109.), (11.7, 18.5, 84.), (7.85, 13., 78.), (25.45, 19., 179.)]       # pixels per foot across and down, pixel of 0 ft: the commonest zooms in the clip
rr = np.arange(1., 45., .02); th = np.deg2rad(np.arange(-5, 130.01, .1))


def rival(P, A, kind):                      # every element on its own channel, focused everywhere: three 45 degree sectors, or the old one-array guess
    n, d, f = (U.N, U.D, np.linspace(U.F0, U.F1, 48)) if kind == 'phased' else (64, 1.645e-3, np.linspace(420e3, 480e3, 12)); r = np.linalg.norm(P, axis=1); t = np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1]) * np.sign(P[:, 1])); ac = np.arcsin(P[:, 0] / r); k = (r > rr[0]) & (r < rr[-1] - .1); r, t, ac, a = r[k], t[k], ac[k], (A[k] / r[k] ** 2)
    fm = f.mean(); a = a * np.sinc(fm * U.WIDE / U.C * np.sin(ac)) ** 2 * np.exp(-2 * r * S.absorb(fm)) * np.exp(-4j * math.pi * fm * r / U.C); i = np.rint((r - rr[0]) / .02).astype(int); out = np.zeros((len(rr), len(th)), complex)
    for q, c in enumerate((S.MID - math.pi / 4, S.MID, S.MID + math.pi / 4) if kind == 'phased' else (S.MID,)):
        m = np.abs(th - c) <= (math.radians(22.5) + 1e-6 if kind == 'phased' else 9); G = np.zeros((len(rr), m.sum()), complex); hb = int(2 * .88 * U.C / fm / (n * d) / (.1 * math.pi / 180)) * 6 + 1; j = np.rint((t - th[0]) / (th[1] - th[0])).astype(int); col = np.full(len(th), -1); col[np.nonzero(m)[0]] = np.arange(m.sum())
        for h in range(-hb, hb + 1):
            jj = j + h; ok = (jj >= 0) & (jj < len(th)); ok[ok] &= col[jj[ok]] >= 0; u = (np.sin(t[ok] - c) - np.sin(th[jj[ok]] - c)) * d / U.C; x = u[:, None] * f; z = np.rint(x); b = ((np.sinc(n * (x - z)) / np.sinc(x - z)) ** 2).mean(1); np.add.at(G, (i[ok], col[jj[ok]]), a[ok] * b)
        out[:, m] = G
    w = np.hanning(7)[1:-1]; w /= w.sum(); out = np.apply_along_axis(lambda v: np.convolve(v, w, 'same'), 0, out); return np.abs(out) ** 2


def pings(kind, seeds):                     # loudness pictures, saved as they finish
    O = []
    for s in seeds:
        f = f'results/pic_{kind}_{s}.npy'
        if not os.path.exists(f):
            P, A = S.lake(s, rmax=RMAX - 1, slope=[.03, .05, .015, .04][s % 4], fish=s >= 100); t0 = time.time()
            I = S.picture(S.echoes(P, A, RMAX), rr, th) if kind == 'steered' else rival(P, A, kind); np.save(f + '.tmp.npy', np.log10(I + 1e-30).astype(np.float16)); os.replace(f + '.tmp.npy', f); print(kind, s, round(time.time() - t0), 's', flush=True)
        O.append(10 * np.load(f).astype(np.float32))
    return O


def screen(I, zoom, off, span, gain, noise=-999.):  # dB picture -> 0..1 level picture, laid out like the real pane
    px, py, x0 = zoom; y0 = py * 1.0 + 1; yy, xx = np.mgrid[0:H, 0:W]; x = (xx - x0) / px * FT; z = (yy - y0) / py * FT; r = np.hypot(x, z); t = np.arctan2(z, x); t = np.where(t < -math.pi / 2, t + 2 * math.pi, t); i = np.rint((r - rr[0]) / .02).astype(int); j = np.rint((t - th[0]) / (th[1] - th[0])).astype(int); ok = (i >= 0) & (i < len(rr)) & (j >= 0) & (j < len(th))
    v = I[np.where(ok, i, 0), np.where(ok, j, 0)]; v = 10 * np.log10(10 ** (v / 10) + 10 ** (noise / 10)) + gain * np.log10(np.maximum(r, .5) / 10); return np.where(ok, np.clip((v - off) / span, 0, 1), 0)


def summary(pics, off, span, gain): return straight([(screen(I, z, off, span, gain), z) for I in pics for z in ZOOMS], least=1)


def fit(pics, real):                        # display only: bottom brightness against angle, and its flicker
    px, py, x0 = ZOOMS[0]; best = None; pk, fl = real['peak_a'], real['flick_a']; use = (PB > 9) & (PB < 45) & np.isfinite(pk)
    for span in (25, 30, 35, 40, 45, 50, 60):
        for gain in (20, 30, 40, 50):
            o0 = np.median([np.percentile(screen(I, ZOOMS[0], -400, 1000, gain), 99) * 1000 - 400 for I in pics[:2]]) - .75 * span
            for off in o0 + np.arange(-12, 13, 4.):
                r = summary(pics[:2], off, span, gain); e = np.nanmean((r['peak'][use] - pk[use]) ** 2) / .05 ** 2 + np.nanmean((r['flick'][use] - fl[use]) ** 2) / .02 ** 2
                if best is None or e < best[0]: best = (e, off, span, gain)
    return best


def score(m, real, half):
    w, p, M = real['w_' + half], real['peak_' + half], real['map_' + half]; ok = (PB > 9) & (PB < 60) & np.isfinite(w) & np.isfinite(m['w']); g = np.isfinite(M) & np.isfinite(m['map']) & (np.abs(DP) <= 10)[None] & ((PB > 9) & (PB < 60))[:, None]
    res = M[g] - m['map'][g]; det = lambda v: v - np.convolve(np.pad(v, 12, 'edge'), np.ones(25) / 25, 'valid')
    return dict(blur_error_pct=round(100 * float(np.median(np.abs(m['w'][ok] / w[ok] - 1))), 1), blur_bias_pct=round(100 * float(np.median(m['w'][ok] / w[ok] - 1)), 1), smear_map_corr=round(float(np.corrcoef(M[g], m['map'][g])[0, 1]), 3), smear_map_rms_level=round(float(np.sqrt((res ** 2).mean())), 3), ripple_corr=round(float(np.corrcoef(det(np.nan_to_num(m['peak'][ok])), det(np.nan_to_num(p[ok])))[0, 1]), 2))


if __name__ == '__main__':
    real = dict(np.load(sys.argv[1])); os.makedirs('results', exist_ok=True); O = {}; V = {}
    for kind in ('steered', 'phased', 'old'):
        pics = pings(kind, range(4)); e, off, span, gain = fit(pics, real); m = summary(pics, off, span, gain); V[kind] = m; O[kind] = dict(display_fitted_on_practice=dict(offset_dB=round(float(off), 1), span_dB=span, distance_gain=gain, misfit=round(float(e), 2)), practice=score(m, real, 'a'), held_out=score(m, real, 'b')); print(kind, json.dumps(O[kind]), flush=True); json.dump(O, open('results/match.json', 'w'), indent=1); np.savez(f'results/read_{kind}.npz', **m)
    O['ceiling_practice_against_held_out'] = score(dict(w=real['w_a'], peak=real['peak_a'], map=real['map_a']), real, 'b'); print(O['ceiling_practice_against_held_out']); json.dump(O, open('results/match.json', 'w'), indent=1)
