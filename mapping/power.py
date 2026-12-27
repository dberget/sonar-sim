"""How much does power buy? Same fish, same lakes, five power levels, 10, 15 and 30 m out (33, 50 and 100 ft; 50 ft is the target), from a boat drifting 1 cm a second. 16 pings in a second, movement as the clue, boat motion cancelled with the mud echo.
Watts are tied to a link-budget estimate that 2 W puts one ping on mud about 1 dB above the noise at 14 m. That estimate could be off by 10 dB either way, so trust the shape more than the exact watts.
Not included: bubbling or overload at high power, and the reach of a bigger sender. Usage: python power.py <processes> <practice> <test>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import quiet as Q, hdr as H, focus as Fo, shake as K, dip as P, fish3d, drift as R
from hdr import D, C, c, pi, lit
WATT = (1, 10, 50, 200, 500); REF = 4.   # the simulators' standard noise matches roughly 4 W
def job(a_):
    seed, YB = a_; Q.calibrate(); Q.CAL['louder'] = 1.; m_, r_, _, a, B, F, d, _ = Q.world(seed, YB); rock = seed % 2 == 0; g = torch.Generator().manual_seed(seed + 5); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item()
    if not rock: F = torch.tensor([0., YB + u(-1., 1.), 4 - u(.15, 1.5)], dtype=D); a, B = 1e-3, torch.tensor([0., YB, 99.], dtype=D); n = 22000; W_ = .07 * YB; rn = lambda: torch.rand(n, generator=g, dtype=D); m_ = (torch.stack([(rn() - .5) * W_, YB - 5 + 8 * rn(), 4 + .012 * torch.randn(n, generator=g, dtype=D)], 1), torch.randn(n, generator=g, dtype=D) * math.sqrt(10 ** -3.8 * W_ * 8 / n), 1)
    T0 = max(0., 2 * (YB - 5.2) / c); P_ = R.path(R.BOAT['slow drift, 1 cm/s'], g); kind, L = fish3d.pick(u); L = max(L, .2); fp, fw = fish3d.make(L, u(-pi, pi), math.radians(6) * u(-1, 1), seed, n=7000, view=(0., -F[1].item(), .5 - F[2].item()), kind=kind); dirn = torch.randn(3, generator=g, dtype=D); dirn = dirn / dirn.norm(); fl = torch.rand(18, 3, 2, generator=g, dtype=D) * 2 - 1; fl = (10 ** (fl[..., 0] / 20) * torch.exp(1j * math.radians(5) * fl[..., 1]))[..., None]; X = [[], []]
    for k in range(P.NP): tx, rx = K.place(torch.zeros(1, dtype=D), P_[k])[0], K.place(P.ALLR, P_[k]); x = Fo.field([m_, r_] if rock else [m_], a, B, tx, rx, T0); X[0].append(x * fl); X[1].append((x + Fo.field([(F + fp + dirn * .03 * P.DT * (k - (P.NP - 1) / 2), fw, 1)], a, B, tx, rx, T0)) * fl)
    full = torch.stack(torch.meshgrid(H.YG + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); pts = p3[(full[:, 1] < 3.9) & lit(p3, a, B) & ((p3 - B).norm(dim=1) - a > .08)]; near = (pts - F).norm(dim=1) < max(.15, .006 * YB); res = []
    for w in WATT:
        q = math.sqrt(REF / w); N = [[Q.noise((18,), g, .75) * q for _ in range(P.NP)] for _ in (0, 1)]; Y = [[Q.base(x + n) for x, n in zip(X[t], N[t])] for t in (0, 1)]
        for un, ix in P.UNIT.items():
            M = [R.leftovers(y, ix, P.lock(y, ix, torch.zeros(P.NP, 4, dtype=D), YB, T0), pts, T0) for y in Y]
            for key in M[0]: res.append((YB, w, un, key, seed, M[0][key].max().item() / q ** 2 if key[1] == 'raw' else M[0][key].max().item(), (M[1][key][near].max().item() if near.any() else 0.) / (q ** 2 if key[1] == 'raw' else 1.), L, rock))
    return res
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); T = {}; os.makedirs('results', exist_ok=True); log = 'results/power_rows.jsonl'; old = [json.loads(q) for q in open(log)] if os.path.exists(log) else []; had = {(q[0][4], q[0][0]) for q in old}; todo = [(s, YB) for s in range(6000, 6000 + nt + N) for YB in (10., 15., 30.) if (s, YB) not in had]; keep = open(log, 'a')
    def add(res): [T.setdefault((YB, w, un), {}).setdefault(tuple(key), []).append((seed, f0, f1, L, rock)) for YB, w, un, key, seed, f0, f1, L, rock in res]
    [add(q) for q in old]
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        it = p.imap_unordered(job, todo)
        for i in range(len(todo)):
            res = it.next(timeout=900)   # a killed worker would otherwise hang this forever; finished rows are saved, so just run it again
            add(res); keep.write(json.dumps(res) + '\n'); keep.flush()
            if i % 24 == 23: print(i + 1, 'of', len(todo), f'{time.time() - t0:.0f} s', flush=True)
    cut = lambda v: sorted(q[1] for q in v)[int(.95 * len(v))]; hit = lambda v, t: round(100 * sum(q[2] > t for q in v) / max(1, len(v))); O = {}
    for un in P.UNIT:
        for YB in (10., 15., 30.):
            print(f'== {un}, {YB:.0f} m ({YB * 3.28:.0f} ft)')
            for w in WATT: V = T[YB, w, un]; tu = {k: [q for q in v if q[0] < 6000 + nt] for k, v in V.items()}; k = max(tu, key=lambda k: hit(tu[k], cut(tu[k]))); v = [q for q in V[k] if q[0] >= 6000 + nt]; t = cut(v); op, rk = [q for q in v if not q[4]], [q for q in v if q[4]]; O[f'{un} | {YB:.0f} m | {w} W'] = r = dict(open=hit(op, cut(op)), boulder=hit(rk, cut(rk)), both=hit(v, t)); print(f"  {w:4d} W: open water {r['open']:3d}% | beside a boulder {r['boulder']:3d}% | {', '.join(k)}")
    json.dump(O, open('results/results_power.json', 'w'), indent=1); print('DONE')
