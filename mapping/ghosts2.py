"""Gemini's warning: a small repeating error in the lowered unit's path makes sharp false copies of the boulder where fish hang. Is it true here, and do the copies give themselves away by moving when the
frequency changes? Fish-free boulder scenes and the same scenes with a fish, 40 m, unit lowered 40 cm. "Agreeing" keeps, at each spot, only the loudness that all three frequency bands share.
Usage: python ghosts2.py <processes> <scenes>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import quiet as Q, hdr as H, focus as Fo, shake as K, dip as P
from hdr import D, C, c, pi, TA, lit
ERR = (0., .02, .04, .1); CYC = (1, 2, 3); IX = list(range(6, 18))
def pic(y, pos, pts, T0): v = torch.stack([P.gather1(y[k], IX, pos[k], pts, T0, Q.OFF) for k in range(P.NP)], 1).mean((1, 2)); b = torch.stack([v[:, j].abs().pow(2).mean(-1) / Q.CAL['nf'][j] for j in range(3)]); return {'plain sum': b.mean(0), 'agreeing bands only': b.amin(0)}
def job(seed):
    Q.calibrate(); Q.CAL['louder'] = 10 ** (-15 / 20); YB = 40.; m, r, f, a, B, F, d, _ = Q.world(seed, YB); T0 = 2 * (YB - 5.2) / c; g = torch.Generator().manual_seed(seed); pos = P.poses(.4); Y = [[], []]
    for k in range(P.NP): tx, rx = K.place(torch.zeros(1, dtype=D), pos[k])[0], K.place(P.ALLR, pos[k]); X = Fo.field([m, r], a, B, tx, rx, T0); Y[0].append(Q.base(X + Q.noise((18,), g, .75))); Y[1].append(Q.base(X + Fo.field([f], a, B, tx, rx, T0) + Q.noise((18,), g, .75)))
    full = torch.stack(torch.meshgrid(H.YG + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); ds = (p3 - B).norm(dim=1) - a; pts = p3[(ds > .1) & (ds < .75) & (full[:, 1] < 3.88) & lit(p3, a, B)]; near = (pts - F).norm(dim=1) < .13; u = B[1:] - K.CEN; u = u / u.norm(); rock = p3[(p3 - B).norm(dim=1) < a + .02]; t = torch.arange(P.NP, dtype=D) / P.NP; out = []
    for e in ERR:
        for n in (CYC if e else (0,)):
            q = pos.clone(); q[:, 1:3] += (e * 1e-3 * torch.sin(2 * pi * n * t))[:, None] * u[None]; z, w = pic(Y[0], q, pts, T0), pic(Y[1], q, pts, T0); R = pic(Y[0], q, rock, T0)
            for k in z: i = int(z[k].argmax()); out.append((e, n, k, 10 * math.log10(z[k][i] / R['plain sum'].max()), (B[2] - a - pts[i, 2]).item(), 10 * math.log10(w[k][near].max() / R['plain sum'].max()) if near.any() else -99.))
    return out
if __name__ == '__main__':
    import torch.multiprocessing as mp; t0 = time.time(); R = {}
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for o in p.imap_unordered(job, range(8000, 8000 + int(sys.argv[2]))):
            for e, n, k, z, h, w in o: R.setdefault((k, e, n), []).append((z, h, w))
    med = lambda v: sorted(v)[len(v) // 2]; print(f'{time.time() - t0:.0f} s. Levels are dB below the boulder itself; "stands out" = fish louder than every false spot in the same scene')
    for (k, e, n), v in sorted(R.items()): print(f'{k:20s} path error {e:4.2f} mm, {n} cycles: loudest false spot {med([q[0] for q in v]):6.1f} dB, {med([q[1] for q in v]) * 100:4.0f} cm above the rock | fish {med([q[2] for q in v]):6.1f} dB | fish stands out in {sum(q[2] > q[0] for q in v)} of {len(v)}')
    json.dump({str(k): v for k, v in R.items()}, open('results/results_ghosts2.json', 'w'))
