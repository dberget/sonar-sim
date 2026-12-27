"""Finds fish one at a time with nobody telling it how many. Saves what it had after each step, so the stopping rule can be set on practice scenes only. Usage: python count.py <piece table> far|near <first scene> <scenes>"""
import json, math, os, sys, time
import numpy as np, torch
import exam as E, finals as F


class Finder:
    def __init__(s, R):
        s.R = R; a, b = F.SET[R.st]['dep']; s.dep = np.arange(a - 2.2, min(b + 2.2, 26.), .05 if R.st == 'far' else .07); s.side = np.arange(-8, 8.01, 1.) if len(R.side) > 1 else np.array([0.]); D, S = [q.ravel() for q in np.meshgrid(s.dep, s.side, indexing='ij')]; W = torch.cat([R.models(D[i:i + 200], S[i:i + 200]) for i in range(0, len(D), 200)]); s.W = (W / W.norm(dim=(1, 2))[:, None, None]).reshape(len(D), *W.shape[1:]); s.lag = np.arange(-.03, .0301, .005); k = torch.tensor(s.lag, dtype=torch.float32, device=W.device)[:, None] * R.k[None]; s.rot = torch.polar(torch.ones_like(k), k); s.sh = (len(s.dep), len(s.side), len(s.lag))

    def match(s, y): return ((s.W.conj() * y[None]).sum(1) @ s.rot.T).reshape(s.sh)      # how well each spot explains y
    def wave(s, q): i, j, l = q; return s.W[i * s.sh[1] + j] * s.rot[l].conj()[None]

    def solve(s, y, Q): V = torch.stack([s.wave(q).reshape(-1) for q in Q]); G = (V.conj() @ V.T).cpu().numpy().astype(complex); b = (V.conj() @ y.reshape(-1)).cpu().numpy().astype(complex); a = np.linalg.solve(G + 1e-4 * np.eye(len(Q)), b); return a, y - (torch.tensor(a, dtype=torch.complex64, device=y.device)[:, None] * V).sum(0).reshape(y.shape)

    def run(s, y, most=5):
        Q, out, left = [], [], y
        for n in range(most + 1):
            m = s.match(left).abs(); top = int(m.argmax()); peak = float(m.reshape(-1)[top]); out.append(dict(left=round(peak, 2), fish=[[round(float(s.dep[q[0]]), 2), round(float(s.side[q[1]]), 1), round(float(abs(a)), 1)] for q, a in zip(Q, A)] if Q else []))
            if n == most: break
            Q.append(tuple(int(v) for v in np.unravel_index(top, s.sh)))
            for _ in range(3):          # re-aim each fish while the others are held
                moved = False
                for j in range(len(Q)):
                    A, left = s.solve(y, Q); own = left + s.wave(Q[j]) * complex(A[j]); z = s.match(own).abs().cpu().numpy(); i, k, l = Q[j]; w = max(2, int(.5 * s.R.ud / (s.dep[1] - s.dep[0]))); lo = max(0, i - w), max(0, k - 2), max(0, l - 2); box = z[lo[0]:i + w + 1, lo[1]:k + 3, lo[2]:l + 3]; t = np.unravel_index(box.argmax(), box.shape); q = tuple(int(u + v) for u, v in zip(lo, t))
                    if q != Q[j] and q not in Q: Q[j] = q; moved = True
                if not moved: break
            A, left = s.solve(y, Q)
        return out


def go(path, st, first, count):
    d = E.load(path); R = E.Reader(d, st); s = Finder(R); name = os.path.basename(path)[:-5]; fn = f'results/count_{name}_{st}.jsonl'; done = {json.loads(l)['scene'] for l in open(fn)} if os.path.exists(fn) else set(); t0 = time.time()
    for n in range(first, first + count):
        if n in done: continue
        g = np.random.default_rng(n); q = F.scene(g, st); gap = q['gap']; base = R.bottom(np.random.default_rng((n, 7)), q['depth']); o = dict(scene=n)
        for ts in (-45, -55):
            a = 10 ** (ts / 20); fish = [(q['dep'] - gap / 2, q['side'], 0., a, q['ph'][0]), (q['dep'] + gap / 2, q['side'] + q['off'], 0., a * q['weak'], q['ph'][1]), (q['dep'] + q['third'][0] * gap, q['side'] + q['third'][1], 0., a * .8, q['ph'][2])]
            for k in range(4):
                if k == 0 and ts == -55: continue
                o[f'{k}{ts}'] = dict(true=[[round(float(v[0]), 3), round(float(v[1]), 2)] for v in fish[:k]], steps=s.run(R.record(base, np.random.default_rng((n, 13, k, -ts)), fish[:k])))
        open(fn, 'a').write(json.dumps(o) + '\n')
    print(name, st, count, 'scenes', round(time.time() - t0), 's', 'grid', s.sh, flush=True)


if __name__ == '__main__': go(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
