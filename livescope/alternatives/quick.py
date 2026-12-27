"""Same search, cheaper first look: 100 ft only, coarser angles. Then the best four of every family, from this and from search.py, get the full locked scoring. Usage: python quick.py <first tries> <refinements> <family number ...> | python quick.py full"""
import json, os, sys, time, numpy as np, core as K, families as M
Q, S, W = 'results/quick.jsonl', 'results/search.jsonl', 'results/full.jsonl'; rd = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []; t0 = time.time()
def row(f, q, d, j, s, c, gap): return dict(family=f, q=q, score=round(s, 3), coverage=round(c, 1), gap=gap, **{k: round(v, 3) if isinstance(v, float) else v for k, v in j.items() if k != 'cover'})
def built(f, q):
    try: d = M.make(f, q)
    except (ValueError, IndexError): return None
    if d is None or len(d.p) != K.N: return None
    ok, gap, hit = d.fit(); return (d, gap) if ok and not hit else None
if sys.argv[1] == 'full':
    b = K.judge(K.lvs34(), 77); have = {(o['family'], json.dumps(o['q'])) for o in rd(W)}; old = rd(S)
    for f in M.FAMILIES:
        top = [o['q'] for o in sorted((o for o in rd(Q) if o['family'] == f), key=lambda o: -o['score'])[:4]] + [o['q'] for o in sorted((o for o in old if o['family'] == f), key=lambda o: -o['score'])[:2]]
        for q in top:
            if (f, json.dumps(q)) in have: continue
            have.add((f, json.dumps(q))); hit = next((o for o in old if o['family'] == f and o['q'] == q), None)
            if hit is None: d, gap = built(f, q); j = K.judge(d, 39 if d.line is None else 77); hit = row(f, q, d, j, *K.points(j, b), gap)
            open(W, 'a').write(json.dumps(hit) + '\n')
        t = max((o for o in rd(W) if o['family'] == f), key=lambda o: o['score'], default=None); print(f'{time.time() - t0:4.0f} s {f:34s}', t and {k: t[k] for k in ('score', 'updown', 'leftright', 'ghost', 'worst_ghost', 'haze', 'strength', 'coverage', 'lines')}, flush=True)
else:
    go = lambda d: K.judge(d, 39 if d.line is None else 77, dps=.45, dph=1.5, rngs=(30.48,)); b = go(K.lvs34()); n1, n2 = int(sys.argv[1]), int(sys.argv[2])
    for f in [M.FAMILIES[int(i)] for i in sys.argv[3:]]:
        mine = [o for o in rd(Q) if o['family'] == f]; r = np.random.default_rng(500 + M.FAMILIES.index(f) + 1000 * len(mine)); k = tries = 0
        while k < n1 + n2 and tries < 60 * (n1 + n2):
            tries += 1; q = M.draw(f, r)
            if k >= n1 and mine:
                w, q = q, dict(sorted(mine, key=lambda o: -o['score'])[:5][r.integers(min(5, len(mine)))]['q']); ks = [a for a in q if a in w]
                for a in r.choice(ks, r.integers(1, 3), replace=False): q[a] = w[a] if not isinstance(q[a], float) or r.random() < .3 else q[a] + .25 * (w[a] - q[a])
            z = built(f, q)
            if z is None: continue
            j = go(z[0]); o = row(f, q, z[0], j, *K.points(j, b), z[1]); mine.append(o); open(Q, 'a').write(json.dumps(o) + '\n'); k += 1
        t = max(mine, key=lambda o: o['score']); print(f'{(time.time() - t0) / 60:4.1f} min {f:34s} {k} of {tries}', {a: t[a] for a in ('score', 'updown', 'leftright', 'ghost', 'haze', 'strength', 'coverage', 'lines')}, flush=True)
