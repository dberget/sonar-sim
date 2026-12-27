"""Independent check of ../../mapping/bounds2.py: its tuned sunflower of small pieces, through this folder's own math (sender included, flat sweep instead of a tapered one)."""
import json, numpy as np, core as K, families as M
q = dict(wc=.84, wl=M.FULL, ga=2.4009958611468987, p=.42547853988337264, fx=1., fu=1.); d = M.make('sunflower broad', q); O = {}
for n, e in (('his tuned sunflower, small pieces', d), ('LVS34 pieces, all separate', K.lvs34(False))):
    for a in (0, 45): r = [w for w in K.judge(e, 77, full=True, psis=(a,), rngs=(30.48,))['rows'] if w['phi'] == 0][0]; O[f'{n}, {a} degrees off'] = {k: round(r[k], 2) for k in ('updown', 'leftright', 'ghost', 'haze', 'strength')}; print(n, a, O[f'{n}, {a} degrees off'], flush=True)
print('fits, gap, overlaps', d.fit()); json.dump(O, open('results/check_bounds.json', 'w'), indent=1)
