import numpy as np, families as M, core as K, time
for f in M.FAMILIES:
    r = np.random.default_rng(1); n = ok = 0; why = []
    for _ in range(60):
        d = M.make(f, M.draw(f, r))
        if d is None: why.append('none'); continue
        a, g, h = d.fit(); ok += a and not h; why.append('ok' if a and not h else f'out {g}' if not a else f'hit {h}')
    print(f, ok, 'of 60;', why[:6])
a, b = K.lvs34(), K.lvs34(False)
for d, n in ((a, 77), (b, 39)): t = time.time(); j = K.judge(d, n); print(d.name, {k: round(v, 2) for k, v in j.items() if isinstance(v, float)}, round(time.time() - t, 1), 's')
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'arrays')); sys.dont_write_bytecode = True
from sunflower468 import geometry
g = geometry('180x32') * 1e3; u = (g[:, 2] - g[:, 1]) / 2 ** .5; print('Codex 180 x 32 sunflower, length with pieces', round(np.ptp(u) + .7, 1), 'mm against 161.7 shell')
