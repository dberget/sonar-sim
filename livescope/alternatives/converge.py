import time, core as K
for q, ns in ((K.lvs34(False), (39, 77, 115, 191)), (K.lvs34(), (77, 153, 229, 305))):
    for n in ns:
        t = time.time(); nt = K.judge.__defaults__; j = K.judge(q, nf=n, full=True); w = max(j['rows'], key=lambda r: r['ghost']); print(f"{q.name:28s} {n:4d} pitches: up-down {j['updown']:.3f}, left-right {j['leftright']:.2f}, ghost {j['ghost']:.1f}, worst {w['ghost']:.1f} at {w['r']:.0f} m, {w['psi']} deg, haze {j['haze']:.1f}, strength {j['strength']:.2f}, {time.time() - t:.1f} s", flush=True)
