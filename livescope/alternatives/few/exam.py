"""Echo tests for few-line designs: the old pair tests, plus side tests (one fish, two fish at one distance) and the 13 random lakes. Rules: SCORING.md. Reuses ../finals.py for the echoes and both readers.
Usage: python exam.py <piece table> far|near|lakes <first scene> <scenes>"""
import json, math, os, sys, time
import numpy as np, torch
import flex as X, core as K, finals as F
sys.path.insert(0, os.path.join(X.H, '..', '..', '..', 'mapping', 'zoom')); from lakes13 import KINDS, sector
K.Model = X.Model; K.judge = lambda d, nf=77, **k: X.K_judge(d, nf, **k)
F.SET['lakes'] = dict(r=29.5, sep=.3556, dep=(4., 8.)); C = K.C


def load(f): t = json.load(open(f)); return X.load(f) if 'strip' in t['pieces'][0] else F.load(f)


class Reader(F.Reader):
    def lake(s, kind, seed):            # the part of a random lake within the looked-at distance, in this file's units (.025 there means -35 dB)
        ch, _ = sector(kind, seed); P = np.concatenate([c[0] for c in ch]); a = np.concatenate([c[1] for c in ch]) * 10 ** (-35 / 20) / .025; d = np.linalg.norm(P, axis=1); k = np.abs(d - s.r) < F.GATE; A = math.radians(F.AIM); x, y, z = P[k].T; return torch.tensor(np.stack([x, y * math.sin(A) - z * math.cos(A), y * math.cos(A) + z * math.sin(A)], 1)), a[k]

    def two_sides(s, Y, I):             # loudest spot, then loudest after taking that one out: (depth, side) twice
        a, b, l = np.unravel_index(I.argmax(), I.shape); g = a * len(s.side) + b; y = (Y * s.rot[l][None]); W = s.models(s.D[g:g + 1], s.S[g:g + 1])[0] / s.n2[g]; y = y - W * (W.conj() * y).sum(); J = s.simple([y * s.rot[l].conj()[None]])[0]; near = np.abs(s.dep - s.dep[a]) < 1.2; v = J[:, :, max(0, l - 1):l + 2].max(2) * near[:, None]; c, d = np.unravel_index(v.argmax(), v.shape); return [(float(s.dep[a]), float(s.side[b])), (float(s.dep[c]), float(s.side[d]))]


def run(path, st, first, count):
    d = load(path); R = Reader(d, st); name = os.path.basename(path)[:-5]; fn = f'results/exam_{name}_{st}.jsonl'; done = {json.loads(l)['scene'] for l in open(fn)} if os.path.exists(fn) else set(); t0 = time.time();
    for n in range(first, first + count):
        if n in done: continue
        g = np.random.default_rng(n); q = F.scene(g, 'far' if st == 'lakes' else st); S = F.SET[st]; gap = math.degrees(S['sep'] / S['r']); q['gap'] = gap; kind = KINDS[n % 13]
        if st == 'lakes': q['dep'] = float(g.uniform(*S['dep'])); q['side'] = float(g.uniform(-6, 6))
        er = torch.polar(torch.tensor(10 ** (q['err'][0] * .5 / 20), dtype=R.m.ft, device=R.m.dv), torch.tensor(np.radians(q['err'][1] * 5.), dtype=R.m.ft, device=R.m.dv)); kw = dict(plain={}) if st == 'lakes' else dict(plain={}, speed=dict(c=C * 1.01), pieces=dict(err=er)); keep = F.mud
        if st == 'lakes': F.mud = lambda *a: R.lake(kind, n)
        base = {k: R.bottom(np.random.default_rng((n, 7)), q['depth'], **v) for k, v in kw.items()}; F.mud = keep
        w = float(g.uniform(4, 10)); s1 = float(g.uniform(-6, 6 - w)) if w < 12 else -6.; jobs = []
        for ts in (-45, -55):
            s = 10 ** (ts / 20); two = [(q['dep'] - gap / 2, q['side'], 0., s, q['ph'][0]), (q['dep'] + gap / 2, q['side'] + q['off'], 0., s * q['weak'], q['ph'][1])]; pair = [(q['dep'], s1, 0., s, q['ph'][0]), (q['dep'] + .1, s1 + w, 0., s * q['weak'], q['ph'][1])]; third = [(q['dep'] + q['third'][0] * gap, q['side'] + q['third'][1], 0., s * .8, q['ph'][2])]
            T = [('none', [], 'plain'), ('one', two[:1], 'plain'), ('plain', two, 'plain'), ('sides', pair, 'plain')] + ([] if st == 'lakes' else [('speed', two, 'speed'), ('pieces', two, 'pieces'), ('three', two + third, 'plain')])
            for k, (nm, fish, how) in enumerate(T):
                if nm == 'none' and ts == -55: continue
                jobs.append((f'{nm}{ts}', R.record(base[how], np.random.default_rng((n, 11, k, -ts)), fish, **kw[how])))
        o = dict(scene=n, kind=kind if st == 'lakes' else 'mud', truth=[q['dep'] - gap / 2, q['dep'] + gap / 2], side=q['side'], sides=[s1, s1 + w])
        for (nm, Y), I in zip(jobs, R.simple([Y for _, Y in jobs])):
            if nm.startswith('sides'): o[nm] = [[round(v, 2) for v in p] for p in R.two_sides(Y, I)]; continue
            full = I
            if st == 'lakes': I = np.where((np.abs(R.dep - q['dep']) < 1.2)[:, None, None], I, 0.)   # told where to look: the question is only whether two show as two
            a, at = R.pair_simple(I); b = R.pair_fit(Y, at); m = (R.dep >= 2) & (R.dep <= 10); o[nm] = dict(simple=None if a is None else [round(float(v), 3) for v in a[:3]] + [float(f'{a[3]:.4g}')], peak=[round(float(v), 3) for v in at[:2]] + [float(f'{at[2]:.4g}')], fit=[round(float(b[0][0]), 3), round(float(b[0][1]), 3), round(b[1], 2), round(b[2], 2)], median=float(f'{np.median(full):.4g}'))
            if st == 'lakes': V = full[m]; i, _, _ = np.unravel_index(V.argmax(), V.shape); o[nm]['spot'] = [round(float(R.dep[m][i]), 3), float(f'{V.max():.4g}')]
        open(fn, 'a').write(json.dumps(o) + '\n')
    print(name, st, count, 'scenes', round(time.time() - t0), 's; own widths', round(R.ud, 2), round(R.lr, 2), 'side grid', len(R.side), flush=True)


if __name__ == '__main__': run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
