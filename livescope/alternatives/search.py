"""Wide search by beam math. Random layouts, then small changes to the best of each family. Every result is saved as it is found. Usage: python search.py <first tries> <refinements> [family number ...]"""
import json, os, sys, time, numpy as np, core as K, families as M
F = 'results/search.jsonl'; n1, n2 = int(sys.argv[1]), int(sys.argv[2]); fam = [M.FAMILIES[int(i)] for i in sys.argv[3:]] or M.FAMILIES; t0 = time.time()
b = K.judge(K.lvs34(), 77); seen = [json.loads(l) for l in open(F)] if os.path.exists(F) else []
def trial(f, q):
    try: d = M.make(f, q)
    except (ValueError, IndexError): return None
    if d is None or len(d.p) != K.N: return None
    ok, gap, hit = d.fit()
    if not ok or hit: return None
    j = K.judge(d, 39 if d.line is None else 77); s, c = K.points(j, b); o = dict(family=f, q=q, score=round(s, 3), coverage=round(c, 1), gap=gap, **{k: round(v, 3) if isinstance(v, float) else v for k, v in j.items() if k != 'cover'}); open(F, 'a').write(json.dumps(o) + '\n'); seen.append(o); return o
if __name__ == '__main__':
    for f in fam:
        r = np.random.default_rng(100 + M.FAMILIES.index(f) + 1000 * sum(s['family'] == f for s in seen)); tries = 0; built = min(n1, sum(s['family'] == f for s in seen))
        while built < n1 and tries < 40 * n1: tries += 1; built += trial(f, M.draw(f, r)) is not None
        k = t2 = 0
        while k < n2 and t2 < 12 * n2 and built:
            t2 += 1; top = sorted((s for s in seen if s['family'] == f), key=lambda s: -s['score'])[:5]; q = dict(top[r.integers(len(top))]['q']); w = M.draw(f, r); ks = [a for a in q if a in w]
            for a in r.choice(ks, r.integers(1, 3), replace=False): q[a] = w[a] if not isinstance(q[a], float) or r.random() < .3 else q[a] + .25 * (w[a] - q[a])
            k += trial(f, q) is not None
        t = max((s for s in seen if s['family'] == f), key=lambda s: s['score'], default=None); print(f'{(time.time() - t0) / 60:5.1f} min {f:34s} built {built} of {tries}', {k: t[k] for k in ('score', 'updown', 'leftright', 'ghost', 'worst_ghost', 'haze', 'strength', 'coverage', 'lines')} if t else 'NONE FIT', flush=True)
    print('baseline', {k: round(v, 2) for k, v in b.items() if isinstance(v, float)}, 'DONE')
