"""The middle ground: pitch steering along the fan, separate lines across it. Zigzag strips inside the LVS34's own X, with every across-position on its own lines. Every column count and width tried, not just the best by score."""
import json, numpy as np, core as K, families as M
b = K.judge(K.lvs34(), 77); O = []
for k in (2, 3, 5, 6):
    for wc in (1.5, 3.):
        best = None
        for sd in range(5 if k > 2 else 1):
            q = dict(K=k, wc=wc, span=13.8, seed=sd); d = M.make('zigzag X, wired', q); ok, gap, hit = d.fit()
            if not ok or hit: continue
            j = K.judge(d, 77); s, c = K.points(j, b); o = dict(family='zigzag X, wired', q=q, score=round(s, 2), coverage=c, gap=gap, **{a: round(v, 2) if isinstance(v, float) else v for a, v in j.items() if a != 'cover'})
            if best is None or s > best['score']: best = o
        if best: O.append(best); print({a: best[a] for a in ('score', 'lines', 'updown', 'leftright', 'ghost', 'worst_ghost', 'haze', 'strength')}, best['q'], flush=True)
json.dump(O, open('results/hybrid.json', 'w'), indent=1)
deep = lambda n, t: round(n * 146 / 156 * np.sin(np.radians(t)) + 8 * np.cos(np.radians(t)), 1)
print('depth a 22.5 degree strip needs: 156 pieces', deep(156, 22.5), 'mm, 100 pieces', deep(100, 22.5), 'mm; broad-side shell allows', 47.8 - 2.5 - 1.5)
