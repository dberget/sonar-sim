"""Spotting fish by their movement, from a boat that is itself moving. 16 pings in about a second, one sender, 12 receivers (160 mm) or 6 (40 mm). The boat drifts, bobs and rolls.
Software works out the boat's path from the mud's echo alone (dip.lock), lines every ping up on the still lake bed, removes what stayed put, and looks at what is left.
Fish are the 3D ones from fish3d.py, any heading, gliding in a random direction. Two alarm rules compete on practice scenes: raw leftover, and leftover judged against how loud the still things at that range are.
The bottom is taken as flat at 4 m. Boulder nearby in half the scenes, none in the rest. Usage: python drift.py <processes> <practice> <test>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import quiet as Q, hdr as H, focus as Fo, shake as K, dip as P, fish3d
from hdr import D, C, c, pi, lit
NP, DT = P.NP, P.DT; BOAT = {'dead still': (0., 0., 0., 0.), 'dock, 1 mm sway': (0., 0., 0., .001), 'slow drift, 1 cm/s': (.01, .005, .3, .001), 'drift, 5 cm/s': (.05, .02, 1., .002)}; SPEED = (0., .003, .03); KNOW = ('ignored', 'cancelled using the mud', 'told the true path')
def path(v, g):
    r = lambda: torch.rand(1, generator=g, dtype=D).item() * 2 - 1; s = lambda: 1. if r() > 0 else -1.; t = torch.arange(NP, dtype=D) * DT; w = lambda a: a * (torch.sin(2 * pi * (.8 + .3 * r()) * t + (p := 3 * r())) - math.sin(p)); return torch.stack([s() * v[0] * t, s() * v[0] * t + w(v[3]), s() * v[1] * t + w(v[3]), math.radians(1) * (s() * v[2] * t + w(50 * v[3]))], 1)
def leftovers(y, ix, pos, pts, T0):
    v = torch.stack([P.gather1(y[k], ix, pos[k], pts, T0, Q.OFF) for k in range(NP)], 1); t = torch.linspace(-1, 1, NP, dtype=D); B = torch.linalg.qr(torch.stack([t ** 0, t, t ** 2], 1))[0].to(C); still = torch.einsum('kq,pkrjo->pqrjo', B, v); left = v - torch.einsum('kq,pqrjo->pkrjo', B, still); nf = Q.CAL['nf']; out = {}
    for how in Q.HOWS:
        M = sum(Q.power(left[:, k, :, j], how) / nf[j] for k in range(NP) for j in range(3)) / (3 * NP); S = sum(Q.power(still[:, 0, :, j], 'plain') / nf[j] for j in range(3)) / 3; r = (pts - torch.tensor([0., .5, .5], dtype=D)).norm(dim=1) if False else pts.norm(dim=1); ring = torch.stack([S[(r - q).abs() < .03].max() for q in r]); out[how, 'raw'] = M; out[how, 'fair'] = M / (1 + .02 * ring)
    return out
def job(a_):
    seed, bn, YB = a_; Q.calibrate(); Q.CAL['louder'] = 1.; m_, r_, _, a, B, F, d, _ = Q.world(seed, YB); rock = seed % 2 == 0; g = torch.Generator().manual_seed(seed + 5); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item()
    if not rock: F = torch.tensor([0., YB + u(-1., 1.), 4 - u(.15, 1.5)], dtype=D); a, B = 1e-3, torch.tensor([0., YB, 60.], dtype=D); n = 22000; W_ = .07 * YB; rn = lambda: torch.rand(n, generator=g, dtype=D); m_ = (torch.stack([(rn() - .5) * W_, YB - 5 + 8 * rn(), 4 + .012 * torch.randn(n, generator=g, dtype=D)], 1), torch.randn(n, generator=g, dtype=D) * math.sqrt(10 ** -3.8 * W_ * 8 / n), 1)
    T0 = max(0., 2 * (YB - 5.2) / c); P_ = path(BOAT[bn], g); kind, L = fish3d.pick(u); L = max(L, .15); fp, fw = fish3d.make(L, u(-pi, pi), math.radians(6) * u(-1, 1), seed, n=7000, view=(0., -F[1].item(), .5 - F[2].item()), kind=kind); dirn = torch.randn(3, generator=g, dtype=D); dirn = dirn / dirn.norm(); fl = torch.rand(18, 3, 2, generator=g, dtype=D) * 2 - 1; fl = (10 ** (fl[..., 0] / 20) * torch.exp(1j * math.radians(5) * fl[..., 1]))[..., None]; Y = {q: [] for q in ('none', .003, .03)}
    for k in range(NP):
        tx, rx = K.place(torch.zeros(1, dtype=D), P_[k])[0], K.place(P.ALLR, P_[k]); X = Fo.field([m_, r_] if rock else [m_], a, B, tx, rx, T0); Y['none'].append(Q.base(X * fl + Q.noise((18,), g, .75)))
        for s in (.003, .03): Y[s].append(Q.base((X + Fo.field([(F + fp + dirn * s * DT * (k - (NP - 1) / 2), fw, 1)], a, B, tx, rx, T0)) * fl + Q.noise((18,), g, .75)))
    full = torch.stack(torch.meshgrid(H.YG[::1] + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); keep = (full[:, 1] < 3.9) & lit(p3, a, B) & ((p3 - B).norm(dim=1) - a > .08); pts = p3[keep]; near = (pts - F).norm(dim=1) < .15; res = []; err = None
    for un, ix in P.UNIT.items():
        for kn in KNOW:
            if bn == 'dead still' and kn != 'ignored': continue
            for tag, y in Y.items():
                pos = torch.zeros(NP, 4, dtype=D) if kn == 'ignored' else P_ if kn.startswith('told') else P.lock(y, ix, torch.zeros(NP, 4, dtype=D), YB, T0)
                if kn.startswith('canc') and tag == 'none' and len(ix) == 12: w = B[1:] - K.CEN if rock else torch.tensor([YB, 2.5], dtype=D); e = (pos - P_)[:, 1:3] @ (w / w.norm()); err = (e - e.mean()).std().item() * 1e3
                for key, M in leftovers(y, ix, pos, pts, T0).items(): i = int(M.argmax()); res.append((bn, YB, un, kn, key, seed, tag, M[i].item(), M[near].max().item() if near.any() else 0., L, bool(rock)))
    return res, (bn, YB, err)
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); R, E = {}, {}; todo = [(s, bn, YB) for s in range(5000, 5000 + nt + N) for YB in (10., 20.) for bn in BOAT]
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for i, (res, e) in enumerate(p.imap_unordered(job, todo)):
            E.setdefault(e[:2], []).append(e[2]); [R.setdefault((bn, YB, un, kn), {}).setdefault(key, {}).setdefault(seed, {}).__setitem__(tag, (top, at, L, rock)) for bn, YB, un, kn, key, seed, tag, top, at, L, rock in res]
            if i % 48 == 47: print(i + 1, 'of', len(todo), f'{time.time() - t0:.0f} s', flush=True)
    O = {}; cut = lambda v: sorted(q['none'][0] for q in v)[int(.95 * len(v))]; hit = lambda v, s: round(100 * sum(q[s][1] > cut(v) for q in v) / max(1, len(v)))
    for YB in (10., 20.):
        for bn in BOAT:
            e = sorted(x for x in E[bn, YB] if x is not None); print(f'== {YB:.0f} m, {bn}.' + (f' Path error after using the mud: middle {e[len(e) // 2]:.3f} mm, worst tenth {e[int(.9 * len(e))]:.2f} mm' if e else ''))
            for un in P.UNIT:
                for kn in KNOW:
                    if (bn, YB, un, kn) not in R: continue
                    V = R[bn, YB, un, kn]; split = {k: ([q for s, q in v.items() if s < 5000 + nt], [q for s, q in v.items() if s >= 5000 + nt]) for k, v in V.items()}; k = max(split, key=lambda k: hit(split[k][0], .003) + hit(split[k][0], .03)); v = split[k][1]; r = {s: hit(v, s) for s in (.003, .03)}; big = [q for q in v if q[.03][2] >= .25]; rk = [q for q in v if q[.03][3]]; t = cut(v); O[f'{YB:.0f} m | {bn} | {un} | {kn}'] = dict(slow=r[.003], normal=r[.03], rule=k); print(f"  {un[:10]:10s} boat motion {kn:26s} fish gliding 3 mm/s {r[.003]:3d}% | 3 cm/s {r[.03]:3d}% | 3 cm/s and 25 cm or longer {round(100 * sum(q[.03][1] > t for q in big) / max(1, len(big))):3d}% | 3 cm/s beside a boulder {round(100 * sum(q[.03][1] > t for q in rk) / max(1, len(rk))):3d}% | {', '.join(k)}")
    json.dump(O, open('results/results_drift.json', 'w'), indent=1); print('DONE')
