"""A fairer, meaner design search. Keeps the best design for every receiver count, height and visor (MAP-Elites) instead of one overall winner, scores each on its WORST kind of lake,
then tries to knock the winners down on lakes they never saw: rougher hardware, a tilt sensor half a degree off, water 0.5% faster than assumed, twice the simulated detail, and a plain evenly spaced twin.
Same total sound energy for every design. Sound bending is not included. Usage: python gauntlet.py <processes> <designs per round> <rounds> <cache dir>   (add 'tiny' for a smoke test)"""
import collections, itertools, json, math, os, random, shutil, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mad as A, lake3d as L3, weird as W
D, C, NP, NB = A.D, A.C, W.NP, W.NB; BASE = dict(mirror=-.98, chop=0., rock=0., weeds=False, snr=20., zerr=.003)
SCN = {'calm': (4., 'hump', BASE), 'weeds, rocks, waves': (4., 'hump', dict(BASE, chop=.05, rock=15., weeds=True, snr=10., zerr=.02)), 'drop-off beside mud': (4., 'ledge', dict(BASE, chop=.02, rock=15., snr=15., zerr=.01)), 'shallow and weedy': (2.2, 'hump', dict(BASE, chop=.03, weeds=True, snr=15., zerr=.01))}
def cache(sn, seed, visor, mean=False):
    depth, kind, cfg = SCN[sn]; cfg = dict(cfg, visor=visor); lake = L3.Lake(seed, depth, kind); g = L3.G(seed * 100 + 1); gg = L3.G(seed + 5); u = lambda: torch.rand(NP, NB, generator=gg, dtype=D) * 2 - 1; r = random.Random(seed); bx = r.uniform(3, 27); ro = math.radians(3. if mean else 1.5) * math.sin(seed); zs = .5 + .02 * math.sin(1.7 * seed); gain, ph, xt, te, N = (1.5, 8., .126, .5, 100000) if mean else (1., 5., .1, .1, 50000)
    x = A.scene(lake, bx, zs, ro, cfg, g, N); x = x * (10 ** (gain * u() / 20) * torch.exp(1j * math.radians(ph) * u()))[..., None]; x = torch.einsum('mn,nbt->mbt', torch.eye(NP, dtype=C) + (W.GAP > 0) * 1j * xt * torch.exp(-W.GAP / 8), x); a, b = int(28 / A.c * A.FS), int(32 / A.c * A.FS); sig = math.sqrt(x[0, 5, a:b].abs().pow(2).quantile(.3).item() / .357 * 10 ** (-cfg['snr'] / 10)); nz = torch.randn(NP, NB, A.NR, dtype=C, generator=g) * sig
    c0 = A.c * (1.005 if mean else 1.); re = ro + math.radians(te) * (r.choice([-1, 1]) if mean else torch.randn(1, generator=g, dtype=D).item()); ze = zs + cfg['zerr'] * torch.randn(1, generator=g, dtype=D).item(); RC = W.RC; sn_ = torch.sin(W.TH + re - A.TA); early = W.POOL[:, None] * sn_[None]; idx = (2 * RC / c0 * A.FS).round().long()[:, None] + torch.arange(-A.HW, A.HW + 1); curve = (RC[None, None] ** 2 - 2 * RC[None, None] * early[..., None] + W.POOL[:, None, None] ** 2).sqrt() - RC[None, None] + early[..., None]; out = torch.zeros(len(W.SH), NB, len(W.PAIRS) + NP, len(RC), len(W.TH), dtype=torch.half); ii, jj = (torch.tensor(v) for v in zip(*W.PAIRS))
    for b in range(NB):
        E = torch.exp(-2j * math.pi * (torch.fft.fftfreq(A.NR, dtype=D) * A.FS + A.F[b]) * early[..., None] / c0); fix = torch.exp(2j * math.pi * A.F[b] / c0 * curve).to(torch.complex64)[..., None] * W.W; al = lambda v: torch.fft.ifft(torch.fft.fft(v)[:, None] * E)[:, :, idx].to(torch.complex64) * fix; ys, yn = al(x[:, b]), al(nz[:, b])
        for k, s in enumerate(W.SH):
            y = ys + yn * s ** -.5; y = y / y.abs().pow(2).sum(-1).mean((0, 1))[None, None, :, None].sqrt(); y = y.permute(2, 1, 0, 3); G = (y @ y.mH).real; out[k, b, :len(W.PAIRS)] = G[:, :, ii, jj].permute(2, 0, 1).half(); out[k, b, len(W.PAIRS):] = torch.diagonal(G, dim1=-2, dim2=-1).permute(2, 0, 1).half()
    return out, ze, A.truth(lake, bx, zs)[::2], sn
def save(a): sn, s, v, f = a; torch.save(cache(sn, s, v), f); return f
def stats(e): e = e.abs() * 100; q = lambda p: round(torch.quantile(e, p).item()); return dict(typical_cm=q(.5), worst5_cm=q(.95), misses_pct=round((e > 50).float().mean().item() * 100, 1))
points = lambda v: v['misses_pct'] + .2 * v['worst5_cm'] + .5 * v['typical_cm']
def fit(a):
    (v, d), files = a; r = collections.defaultdict(list)
    for f in files[v]:
        if f not in W.MEM: W.MEM[f] = torch.load(f, mmap=True)
        r[W.MEM[f][3]].append(W.errors(d, W.MEM[f])[1])
    return (v, d), max(points(stats(torch.stack(q))) for q in r.values())
def exam(a): sn, s, v, mean, ds = a; m = cache(sn, s, v, mean); return [(v, mean, sn, k, W.errors(d, m)[1].float()) for k, d in ds]
CNT, HGT, VIS = [2, 3, 4, 6, 8, 14], [15, 31, 60, 140, 300], [0., .02]; rxs = lambda d: sorted({m for _, _, r in d for m in r}); near = lambda v, g: min(g, key=lambda q: abs(q - v))
def cell(v, d): r = rxs(d); return v, next(c for c in CNT if len(r) <= c), next(h for h in HGT if W.MM[r[-1]] - W.MM[r[0]] <= h)
MIX = {1: [0], 2: [1, 1], 3: [1, 2, 2], 4: [2] * 4, 5: [1, 2, 3, 3, 3], 6: [2, 2] + [3] * 4}; mix = lambda n, r: r.sample(m, n) if (m := MIX.get(n, [3] * n)) else m
def rand(r):
    h = r.choice(HGT); lo = r.randrange(0, 4); ok = [i for i in range(NP) if 0 <= W.MM[i] - W.MM[lo] <= h]; m = r.randint(2, max(2, len(ok))); ok = ok if len(ok) > 1 else [lo, lo + 1]; rx = sorted(r.sample(ok, min(m, len(ok)))); nb = r.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 8, 12]); bs = sorted(r.sample(range(NB), nb)); return r.choice(VIS), tuple((b, s, tuple(rx)) for b, s in zip(bs, mix(nb, r)))
def child(r, p, q):
    v, d = p; rx = set(rxs(d)); bs = {b for b, _, _ in d}; k = r.random()
    if k < .25: bs = {b for b, _, _ in q[1]}
    elif k < .5: rx = set(rxs(q[1]))
    for _ in range(r.randint(1, 2)):
        t = r.random()
        if t < .3 and len(rx) > 2: rx.discard(r.choice(sorted(rx)))
        elif t < .6: rx.add(r.randrange(NP))
        elif t < .8 and len(bs) > 1: bs.discard(r.choice(sorted(bs)))
        else: bs.add(r.randrange(NB))
    if r.random() < .15: v = r.choice(VIS)
    rx = tuple(sorted(rx)); bs = sorted(bs); sh = mix(len(bs), r); lone = r.random() < .12 and len(rx) > 3
    return v, tuple((b, s, tuple(sorted(r.sample(rx, r.randint(2, len(rx))))) if lone else rx) for b, s in zip(bs, sh))
def twin(d):  # same receiver count, height and bands, evenly spaced
    r = rxs(d); lo, hi = W.MM[r[0]], W.MM[r[-1]]; t = sorted({near(lo + (hi - lo) * i / (len(r) - 1), W.MM) for i in range(len(r))}); return tuple((b, s, tuple(W.MM.index(q) for q in t)) for b, s, _ in d)
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); tiny = 'tiny' in sys.argv; n, rounds, tmp = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; os.makedirs(tmp); t0 = time.time(); log = lambda *a: print(*a, f'[{(time.time() - t0) / 60:.1f} min]', flush=True); P = W.NAMED['OUR PLAN: 6 receivers, 450']; P4 = W.same(W.PLAN, [270, 330, 450, 570]); rr = random.Random(21); elite, seen = {}, {}
    try:
        with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
            files = {v: [] for v in VIS}; jobs = [(sn, 1000 + 10 * i + j, v, f'{tmp}/{i}-{j}-{v}.pt') for i, sn in enumerate(list(SCN)[:2 if tiny else 4]) for j in range(1 if tiny else 8) for v in VIS]
            for f in p.imap_unordered(save, jobs): files[float(f[:-3].rsplit('-', 1)[1])].append(f)
            log('practice lakes ready'); pop = [rand(rr) for _ in range(n * 2)] + [(v, d) for v in VIS for d in (P, P4)]
            for k in range(rounds + 1):
                for g_, sc in p.imap_unordered(fit, [(g_, files) for g_ in dict.fromkeys(pop) if g_ not in seen], chunksize=4):
                    seen[g_] = sc; q = cell(*g_)
                    if q not in elite or sc < elite[q][0]: elite[q] = (sc, g_)
                log(f'round {k}: {len(seen)} designs, {len(elite)} slots filled, our plan', *[round(seen[v, P], 1) for v in VIS], 'best', round(min(s for s, _ in elite.values()), 1)); el = [g_ for _, g_ in elite.values()]; pop = [child(rr, rr.choice(el), rr.choice(el)) for _ in range(n)]
            fin = {v: {'OUR PLAN': P, 'our plan, 4 pitches': P4} for v in VIS}
            for (v, m, h), (_, (_, d)) in sorted(elite.items()): fin[v][f'{m:2d} rx, {h:3d} mm'] = d; fin[v][f'{m:2d} rx, {h:3d} mm, even twin'] = twin(d)
            X = collections.defaultdict(list); E = [(sn, 2000 + 20 * i + j, v, mean, list(fin[v].items())) for j in range(1 if tiny else 16) for mean in (False, True) for v in VIS for i, sn in enumerate(list(SCN)[:2 if tiny else 4])]; log('final exam,', len(E), 'lakes'); done = 0
            for out in p.imap_unordered(exam, E):
                for v, mean, sn, k, e in out: X[v, k, mean, sn].append(e.clone())
                done += 1
                if done % 24 == 0: log(done, 'lakes done')
        O = []
        for v in VIS:
            for k, d in fin[v].items(): S = {m: {sn: stats(torch.stack(X[v, k, m, sn])) for sn in SCN if (v, k, m, sn) in X} for m in (False, True)}; w = {m: max(map(points, S[m].values())) for m in S}; O.append(dict(visor=v, name=k, design=W.say(d), normal=S[False], mean=S[True], worst=round(w[False], 1), worst_mean=round(w[True], 1)))
        json.dump(dict(finalists=O, tried=len(seen), elites=[(list(c), s, W.say(g_[1])) for c, (s, g_) in sorted(elite.items())]), open('results/results_gauntlet.json' if not tiny else tmp + '.json', 'w'))
        for v in VIS:
            print('== visor', int(v * 1000), 'mm. Penalty on the worst kind of lake: normal | harsh checks | evenly spaced twin, harsh || typical/worst 5% cm, missed on calm and weedy lakes, normal'); T = {o['name']: o for o in O if o['visor'] == v}
            for o in sorted((o for o in T.values() if 'twin' not in o['name']), key=lambda o: o['worst_mean']): t = T.get(o['name'] + ', even twin'); s = list(o['normal'].values())[:2]; print(f"  {o['name']:20s} {o['worst']:6.1f} | {o['worst_mean']:6.1f} | {t['worst_mean'] if t else float('nan'):6.1f} ||", ' | '.join(f"{q['typical_cm']:3d}/{q['worst5_cm']:3d} {q['misses_pct']:4.1f}%" for q in s), '|', o['design'][:150])
        log('DONE')
    finally: shutil.rmtree(tmp, ignore_errors=True)
