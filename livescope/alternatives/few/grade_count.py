"""Grades count.py by the rules in SCORING.md. Stopping levels from practice scenes only. Usage: python grade_count.py"""
import glob, json, math, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); SP = dict(far=math.degrees(.3556 / 30.48), near=math.degrees(.1778 / 10.06)); TS = ('-45', '-55'); EDGE = dict(far=9 + 2.2 - .05 - .5, near=25 + 1 - .07 - .5)
def lik(k, n, z=1.96): p = k / n; c, w = p + z * z / 2 / n, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return [round(100 * max(0, (c - w) / (1 + z * z / n))), round(100 * min(1, (c + w) / (1 + z * z / n)))]
def stop(steps, base, share, edge):      # the fish list it would have reported; answers at the lowest edge are the bottom
    loud = 0.; steps = [dict(left=s['left'], fish=[f for f in s['fish'] if f[0] <= edge]) for s in steps]
    for s in steps:
        loud = max([loud] + [f[2] for f in s['fish']])
        if s['left'] < max(base, share * max(loud, 0.)): return s['fish']
    return steps[-1]['fish']
def marks(got, true, tol):               # pair each true fish with the nearest unused answer
    used, hit = set(), 0
    for t in sorted(true):
        c = sorted((abs(g[0] - t[0]), i) for i, g in enumerate(got) if i not in used)
        if c and c[0][0] < tol: used.add(c[0][1]); hit += 1
    return hit, len(got) - hit
def table(S, lv, tol, edge):
    r = {}
    for k in S[0]:
        if k == 'scene': continue
        m = [marks(stop(o[k]['steps'], *lv, edge), o[k]['true'], tol) for o in S]; n = int(k[0]); r[k] = dict(right=float(np.mean([h == n and f == 0 for h, f in m])), found=float(np.mean([h / n for h, _ in m])) if n else None, false=float(np.mean([f for _, f in m])), many=float(np.mean([h + f > n for h, f in m])), n=len(m))
    return r
O = {}
for f in sorted(glob.glob('results/count_*.jsonl')):
    name, st = os.path.basename(f)[6:-6].rsplit('_', 1); R = [json.loads(l) for l in open(f)]; P, E = [o for o in R if 28000 <= o['scene'] < 29000], [o for o in R if o['scene'] >= 29000]; tol = .35 * SP[st]
    if len(P) < 80 or len(E) < 20: continue
    best = None
    for b in (4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 25, 30, 40):
        for s in (0., .03, .05, .07, .1, .13, .16, .2, .25, .3, .4):
            t = table(P, (b, s), tol, EDGE[st]); ok = t['0-45']['many'] <= .02 and max(t['1-45']['many'], t['1-55']['many']) <= .05; v = np.mean([t[k]['right'] for k in ('2-45', '3-45', '2-55', '3-55')])
            if ok and (best is None or v > best[0] + 1e-9): best = (v, b, s)
    if best is None: print(name, st, 'no setting meets the alarm limits'); continue
    t = table(E, best[1:], tol, EDGE[st]); O.setdefault(st, {})[name] = dict(level=best[1], share=best[2], exam=len(E), empty_false_pct=round(100 * t['0-45']['many'], 1), **{k: dict(right=round(100 * v['right']), likely=lik(round(v['right'] * v['n']), v['n']), found=round(100 * v['found']), false_per_scene=round(v['false'], 2)) for k, v in t.items() if k != '0-45'})
json.dump(O, open('results/count.json', 'w'), indent=1)
for st, d in O.items():
    print(f'\n{st}: count right and every fish placed, at -45 dB (likely range), then -55 dB')
    for n, r in sorted(d.items(), key=lambda q: -q[1]['3-45']['right']): print(f"{n:16s} n={r['exam']:3d} stop at {r['level']} or {r['share']} | " + ' | '.join(f"{k} fish {r[f'{k}-45']['right']}% {r[f'{k}-45']['likely']} / {r[f'{k}-55']['right']}%, found {r[f'{k}-45']['found']}%, false {r[f'{k}-45']['false_per_scene']}" for k in (1, 2, 3)) + f" | empty water false {r['empty_false_pct']}%")
