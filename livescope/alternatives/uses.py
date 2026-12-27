"""Same LVS34 layout, different uses. Each strip cut into segments, each segment with its own 4 phase lines; sent by pitch steering (as Garmin) or as one wide ping. Beam math, same scoring."""
import json, numpy as np, core as K
from save_tables import save
d = K.lvs34(); b = K.judge(d, 77); i = np.tile(np.arange(156), 3); O = []
def show(e, n=77): j = K.judge(e, n); s, c = K.points(j, b); o = dict(name=e.name, score=round(s, 2), coverage=round(c, 1), **{k: round(v, 2) if isinstance(v, float) else v for k, v in j.items() if k != 'cover'}); O.append(o); print({k: o[k] for k in ('name', 'score', 'lines', 'pings', 'updown', 'leftright', 'ghost', 'worst_ghost', 'haze', 'strength')}, flush=True); return e
show(d); show(K.lvs34(False), 39)
for wide in (False, True):
    for S in (1, 2, 4, 6, 13): show(K.mixed(d, (d.strip * S + i * S // 156) * 4 + d.phase, wide, f"{'wide' if wide else 'steered'} sending, {S} segment{'s' * (S > 1)} a strip"))
    if not wide: show(K.mixed(d, np.arange(468), wide, 'steered sending, every piece its own listening line'))
json.dump(O, open('results/uses.json', 'w'), indent=1)
