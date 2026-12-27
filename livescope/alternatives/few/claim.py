import torch, numpy as np, flex as X, core as K
show = lambda d, j: print(f"{d.name:34s} receive {d.amps:3d} send {d.sends} | up-down {j['updown']:.3f} left-right {j['leftright']:.1f} ghost {j['ghost']:.1f}/{j['worst_ghost']:.1f} haze {j['haze']:.1f} hears {j['strength']:.2f}", flush=True)
a = K.lvs34(); j = X.judge(a); print('old baseline', {k: round(v, 3) for k, v in j.items() if isinstance(v, float)})
for S in (1, 2, 4): [show(d, X.judge(d)) for d in (X.lvs34(False, S), X.lvs34(True, S))]
