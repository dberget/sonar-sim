"""Lets the computer breed sensor designs: which receiver heights and which frequencies, 2 to 4 of each, same total sound energy. Breeds on 8 lakes, then judges the winners on 16 it never saw.
Also the controls for mad.py: the surface trick with the reflection switched off. Usage: python evolve.py <processes> <cache dir>"""
import json, math, os, random, shutil, sys, time, itertools
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mad as A, lake3d as L3
D, C = A.D, A.C; POOL = torch.tensor([0, 6.75, 13, 18.25, 21.5, 24.5, 31, 40.5, 55], dtype=D) / 1e3; NP = len(POOL); PLAN = [0, 1, 2, 4, 6, 7]; PAIRS = [(a, b) for a in range(NP) for b in range(a + 1, NP)]; PI = {p: i for i, p in enumerate(PAIRS)}
HARD, CALM, RIP = list(A.CASES)[2], list(A.CASES)[0], list(A.CASES)[1]; NOM = 'control: no reflection at all'; A.CASES[NOM] = dict(A.CASES[CALM], mirror=0.)
def observe(cn, seed, i, n):
    A.S6 = POOL; cfg = A.CASES[cn]; lake = L3.Lake(seed, 4., 'hump'); g = L3.G(seed * 100 + i); gg = L3.G(seed + 5); u = lambda *s: torch.rand(*s, generator=gg, dtype=D) * 2 - 1; flaw = 10 ** (u(NP + 2, 11) / 20) * torch.exp(1j * math.radians(5) * u(NP + 2, 11)); flaw[NP:] = 10 ** (u(2, 11) / 20)
    bx = 2 + 26 * (i + .5) / n; roll = math.radians(1.5) * math.sin(2.1 * i + seed); zs = .5 + .02 * math.sin(1.7 * i); x = A.scene(lake, bx, zs, roll, cfg, g) * flaw[..., None]; y = x[:NP].clone(); y[1:] += .1j * x[:NP - 1]; y[:-1] += .1j * x[1:NP]; x = torch.cat([y, x[NP:]])
    a, b = int(28 / A.c * A.FS), int(32 / A.c * A.FS); sig = math.sqrt(x[0, 3, a:b].abs().pow(2).quantile(.3).item() / .357 * 10 ** (-cfg['snr'] / 10)); nz = torch.randn(NP + 2, 11, A.NR, dtype=C, generator=g); return x, nz, sig, roll + math.radians(.1) * torch.randn(1, generator=g, dtype=D).item(), zs + cfg['zerr'] * torch.randn(1, generator=g, dtype=D).item(), A.truth(lake, bx, zs)
R2, T2 = slice(None, None, 2), slice(None, None, 2); RCs, THs = A.RC[R2], A.TH[T2]; W = A.HN / A.HN.sum()
def cache(a):  # every pair of receivers, every band, so any design is just a sum
    cn, seed, i, path = a; x, nz, sig, roll, zs, T = observe(cn, seed, i, 2); idx = A.IT[R2][:, None] + torch.arange(-A.HW, A.HW + 1); sh = POOL[:, None] * torch.sin(THs + roll - A.TA)[None] / A.c; out = torch.zeros(4, 11, len(PAIRS) + NP, len(RCs), len(THs))
    for b in range(11):
        w = 2 * math.pi * (torch.fft.fftfreq(A.NR, dtype=D) * A.FS + A.F[b]); E = torch.exp(-1j * w[None, None] * sh[..., None])
        for K in range(1, 5):
            X = torch.fft.fft(x[:NP, b] + nz[:NP, b] * sig * math.sqrt(K)); y = torch.fft.ifft(X[:, None] * E)[:, :, idx].to(torch.complex64) * W.sqrt().float(); e = y.abs().pow(2).sum(-1).mean(1); n0 = e.mean(0)[None, None, :, None].sqrt(); y = y / n0
            for j, (p, q) in enumerate(PAIRS): out[K - 1, b, j] = (y[p] * y[q].conj()).real.sum(-1).T
            out[K - 1, b, len(PAIRS):] = y.abs().pow(2).sum(-1).transpose(1, 2)
    torch.save((out.half(), zs, T[R2], cn), path); return path
MEM = {}
def depth(tot, zs): th = torch.asin(((A.Z[None] - zs) / RCs[:, None]).clamp(-.03, .9998)); i = ((torch.rad2deg(th) + 2) / .6).clamp(0, len(THs) - 1.001); k = i.long(); f = i - k; r = torch.arange(len(RCs))[:, None]; return torch.where((A.Z[None] - zs) < RCs[:, None] * .9998, tot[r, k] * (1 - f) + tot[r, k + 1] * f, torch.tensor(-1e3, dtype=D))
def fit(a):
    (rx, bd), files = a; r = {}; pr = [PI[p] for p in itertools.combinations(rx, 2)]; own = [len(PAIRS) + m for m in rx]
    for f in files:
        if f not in MEM: MEM[f] = torch.load(f, mmap=True)
        S, zs, T, cn = MEM[f]; s = S[len(bd) - 1, list(bd)]; e = s[:, own].double().sum(1); P = e + 2 * s[:, pr].double().sum(1); tot = -A.LOOK * len(rx) * torch.log((1 - P / (len(rx) * e)).clamp(min=3e-3)).sum(0); r.setdefault(cn, []).append(A.track(depth(tot, zs), J=15, lam=.25) - T)
    q = [A.stats(torch.stack(v)) for v in r.values()]; return (rx, bd), sum(v['misses_pct'] + .3 * v['worst10_cm'] + .5 * v['typical_cm'] for v in q) / len(q)
def breed(pool, files, M, log):
    rng = random.Random(M); new = lambda: (tuple([0] + sorted(rng.sample(range(1, NP), M - 1))), tuple(sorted(rng.sample(range(11), rng.randint(1, 4))))); seen = {}; pop = list({new() for _ in range(120)})
    for gen in range(9):
        for d, v in pool.imap_unordered(fit, [(d, files) for d in pop if d not in seen]): seen[d] = v
        top = sorted(seen, key=seen.get)[:14]; kids = set()
        while len(kids) < 60:
            p, q = rng.choice(top), rng.choice(top); rx = set(rng.sample(sorted(set(p[0][1:]) | set(q[0][1:])), M - 1)); b = set(rng.choice((p, q))[1])
            if rng.random() < .5: rx.discard(rng.choice(sorted(rx))); rx.add(rng.choice([k for k in range(1, NP) if k not in rx]))
            if rng.random() < .7: (b.discard(rng.choice(sorted(b))) if len(b) > 1 and rng.random() < .6 else None); (b.add(rng.randrange(11)) if len(b) < 4 else None)
            kids.add((tuple([0] + sorted(rx)), tuple(sorted(b))))
        pop = list(kids)
    print(f'{M} receivers: tried {len(seen)} designs', [(tuple(round(POOL[i].item() * 1e3, 2) for i in d[0]), tuple(int(A.F[b] / 1e3) for b in d[1]), round(seen[d], 1)) for d in top[:3]], flush=True); return top[0]
def final(a):
    cn, seed, best = a; res = []
    for i in range(6):
        x, nz, sig, ro, zs, T = observe(cn, seed, i, 6); Y = lambda b: x + nz * sig * math.sqrt(len(b)); arr = lambda r, b: A.array(Y(b), r, b, ro, zs); al = list(range(11)); o = {}
        if cn != NOM:
            o['our plan: 6 receivers, 450 kHz'] = arr(PLAN, [3])
            for M, (r, b) in best.items(): o[f'bred: {M} receivers, {len(b)} bands'] = arr(list(r), list(b))
            o['2 receivers (0, 40.5), low half of bands'] = arr([0, 7], [0, 1, 2, 3, 4]); o['6 receivers, 270 + 330 + 390 + 450'] = arr(PLAN, [0, 1, 2, 3])
        m = A.mirror(Y(al), al, zs); o['1 receiver + surface'] = m; p = A.pitch(Y(al), A.BL, NP, al, ro, zs, sig ** 2 * 11); o['pitch bar + 1 receiver + surface'] = p + m
        if cn != NOM: g = (A.RC[:, None] > 12).to(D) * .5; k = o['bred: 2 receivers, %d bands' % len(best[2][1])]; o['bred 2 receivers + surface past 12 m'] = k + g * m; o['our plan + surface past 12 m'] = o['our plan: 6 receivers, 450 kHz'] + g * m
        for k, s in o.items(): res.append((cn, k, (A.Z[s.argmax(1)] - T).float(), (A.track(s) - T).float()))
    return res
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); d = sys.argv[2]; os.makedirs(d); t0 = time.time(); say = lambda *a: print(*a, f'[{time.time() - t0:.0f} s]', flush=True)
    try:
        with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
            files = list(p.imap_unordered(cache, [(cn, s, i, f'{d}/{k}-{s}-{i}.pt') for k, cn in enumerate((CALM, HARD)) for s in range(700, 708) for i in range(2)])); say('training lakes ready'); best = {M: breed(p, files, M, say) for M in (2, 3, 4)}; say('breeding done'); R = {}
            for out in p.imap_unordered(final, [(cn, s, best) for s in range(800, 816) for cn in (HARD, CALM, RIP, NOM)]):
                for cn, k, a, b in out: R.setdefault((cn, k), []).append((a.clone(), b.clone()))
        O = {'bred': {M: dict(mm=[round(POOL[i].item() * 1e3, 2) for i in r], khz=[A.F[b] / 1e3 for b in bd]) for M, (r, bd) in best.items()}}
        for cn in (CALM, RIP, HARD, NOM):
            say('==', cn)
            for k in [q[1] for q in R if q[0] == cn]: a, b = (torch.stack(v) for v in zip(*R[cn, k])); r = O[cn + ' | ' + k] = dict(raw=A.stats(a), tracked=A.stats(b), tracked_far=A.stats(b[:, A.RC > 15])); print(f'  {k:42s}', *[f"{n} {v['typical_cm']:4d}/{v['worst10_cm']:4d} cm {v['misses_pct']:5.1f}% missed |" for n, v in r.items()])
        json.dump(O, open('results/results_evolve.json', 'w'), indent=1); print('DONE')
    finally: shutil.rmtree(d)
