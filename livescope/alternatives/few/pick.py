"""Finalists: best locked score per tier that keeps the fan, best side-sensing design per tier (left-right under 12 degrees), best all-forward design at 16 lines or fewer, and the plain three-strip version of it. Full locked scoring for each. Then the same tables go to the trained reader."""
import json, numpy as np, flex as X, core as K
R = [json.loads(l) for l in open('results/search.jsonl')]; best = lambda face, t, ok=lambda o: True: max((o for o in R if o['q']['face'] == face and o['q']['tier'] == t and ok(o)), key=lambda o: o['score'], default=None); T = {'lvs34_wired12': None, 'lvs34_pairs6': None, 'segments2_12': None, 'segments4_24': None}; b = X.judge(X.lvs34()); O = {}
for t in (16, 24, 32, 48):
    T[f'full{t}'] = best('X', t, lambda o: o['coverage'] >= 95); T[f'side{t}'] = best('X', t, lambda o: o['coverage'] >= 94 and o['leftright'] < 12 and (t > 16 or o['pings'] == 2))
T['forward16'] = best('same', 16); T['forward48'] = best('same', 48)
r = np.random.default_rng(5); z = None
for _ in range(60):                     # family 1: three whole strips, uneven gaps, nothing else
    g = float(r.uniform(-.8, .8)); e = float(r.uniform(6, 19)); q = dict(face='same', tier=16, cols=1, segs=1, order='blocks', seed=0, span=1., wc=float(r.choice([3., 3.8, 4.7])), defocus=float(r.choice([0., .2, .4, .6, .8])), share=1, tilt=22.5, room=0., lanes=[-e, g * (e - 5), e]); d = X.build(q); ok, _, hit = d.fit()
    if ok and not hit: j = X.judge(d, dps=.45, psis=(46, 52, 58, 64), rngs=(30.48,)); s = -j['ghost'] - 3 * np.log2(j['leftright'])
    else: continue
    if z is None or s > z[0]: z = (s, q)
T['forward_plain6'] = dict(q=z[1])
for k, o in T.items():
    if o is None and not k.startswith(('lvs34', 'segments')): print(k, 'none'); continue
    d = X.load(f'pieces/{k}.json') if o is None else X.build(o['q'])
    if o: X.save(d, f'pieces/{k}.json', made_from=o['q'])
    fwd = k.startswith('forward'); j = X.judge(d, **({'psis': (-20, -10, -5, 46, 52, 58, 64)} if fwd else {})); s, c = K.points(j, b); O[k] = dict(receive=d.amps, send=d.sends, pings=d.pings, score=None if fwd else round(s, 2), coverage=round(c, 1), **{a: round(v, 2) for a, v in j.items() if isinstance(v, float)}); print(k, O[k], flush=True)
json.dump(O, open('results/finalists.json', 'w'), indent=1)
