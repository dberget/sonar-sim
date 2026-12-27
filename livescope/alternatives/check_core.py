import time, json, math, numpy as np, torch, core as K
d, e = K.lvs34(), K.lvs34(False); print('fits, gap, overlaps:', d.fit(), 'lines', d.lines, e.lines)
g = np.random.default_rng(0); P = 3.05 * K.look(torch.tensor(g.uniform(-1.1, 1.1, 40)), torch.tensor(g.uniform(-.2, .2, 40)))
for q in (d, e): a, b = K.Model(q, K.band(39)).lines(P).cpu().to(torch.complex128), K.Model(q, K.band(39), 'cpu').lines(P); print(q.name, 'GPU single against CPU double, worst relative error', f"{float((a - b).abs().max() / b.abs().max()):.1e}")
for q in (d, e): t = time.time(); j = K.judge(q, full=True); print(q.name, {k: round(v, 2) for k, v in j.items() if isinstance(v, float)}, round(time.time() - t, 1), 's'); print('   up-down by angle at 100 ft', [(w['psi'], round(w['updown'], 2)) for w in j['rows'] if w['r'] > 10 and w['phi'] == 0], 'at 10 ft', [round(w['updown'], 2) for w in j['rows'] if w['r'] < 10 and w['phi'] == 0])
