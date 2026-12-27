"""The faint curve under the real bottom: is it sound that went bottom, surface, target, home? Scored on the held-out half, only in the area under the bottom.
Bounce strength 0.3 is a guess; nothing is fitted here. Usage: python -I ghost.py <real_summary.npz> <none|own|together>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sim as S, compare as Q
from measure import PB, DP
real = dict(np.load(sys.argv[1])); way = sys.argv[2]; S.MID = np.radians(72.); d = json.load(open('results/fitted_steered.json'))['steered']['fitted_on_practice']; O = []
for s in range(4):
    f = f'results/ghost_{way}_{s}.npy'
    if not os.path.exists(f): P, A = S.lake(s, rmax=Q.RMAX - 1, slope=[.03, .05, .015][s % 3], fish=False); np.save(f, np.log10(S.picture(S.echoes(P, A, Q.RMAX, bounce=0. if way == 'none' else .3, together=way == 'together'), Q.rr, Q.th) + 1e-30).astype(np.float16))
    O.append(10 * np.load(f).astype(np.float32))
m = Q.summary(O, d['offset_dB'], d['span_dB'], d['distance_gain'])['map']; reg = ((PB >= 16) & (PB <= 40))[:, None] & ((DP >= 4) & (DP <= 14))[None]; M = real['map_b']; g = reg & np.isfinite(M) & np.isfinite(m); A = real['map_a']; h = g & np.isfinite(A)
o = dict(way=way, cells=int(g.sum()), corr_under_bottom=round(float(np.corrcoef(M[g], m[g])[0, 1]), 2), real_halves_agree=round(float(np.corrcoef(M[h], A[h])[0, 1]), 2), mean_level=dict(real=round(float(M[g].mean()), 3), simulated=round(float(m[g].mean()), 3))); json.dump(o, open(f'results/ghost_{way}.json', 'w')); np.save(f'results/ghostmap_{way}.npy', m); print(json.dumps(o))
