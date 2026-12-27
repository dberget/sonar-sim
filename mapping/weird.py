"""Thousands of odd sonar designs: 2 to 14 receivers from touching to 30 cm apart, 90 kHz to 1.5 MHz, uneven loudness, and receivers that do not all hear the same bands.
A design is {band: (share of the sound energy, receivers that listen)}. Shares add to 1 or less, so every design gets the same total energy. Near-field curvature is included, sound bending is not.
Not modeled: how mud's loudness changes with pitch, and whether one transducer could really cover the range. Usage: python weird.py <processes> <random designs> <cache dir>"""
import json, math, os, random, shutil, sys, time, itertools, collections
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mad as A, lake3d as L3
D, C = A.D, A.C; MM = [0, 1.7, 3.4, 6.75, 10, 13, 21.5, 31, 40.5, 60, 90, 140, 210, 300]; KHZ = [90, 150, 210, 270, 330, 450, 570, 690, 870, 1050, 1250, 1500]; POOL = torch.tensor(MM, dtype=D) / 1e3; NP, NB = len(MM), len(KHZ); SH = [1, .5, .25, .0833]
A.F, A.S6, A.HALF, A.WED, A.EXTRA = [k * 1e3 for k in KHZ], POOL, 4., 20, 0
PAIRS = list(itertools.combinations(range(NP), 2)); PI = {p: i for i, p in enumerate(PAIRS)}; CALM, HARD = list(A.CASES)[0], list(A.CASES)[2]; RC, TH = A.RC[::2], A.TH[::2]; W = (A.HN / A.HN.sum()).sqrt().float(); GAP = (POOL[:, None] - POOL[None]).abs() * 1e3
def cache(cn, seed, i, n):
    cfg = A.CASES[cn]; lake = L3.Lake(seed, 4., 'hump'); g = L3.G(seed * 100 + i); gg = L3.G(seed + 5); u = lambda: torch.rand(NP, NB, generator=gg, dtype=D) * 2 - 1; bx = 2 + 26 * (i + .5) / n; ro = math.radians(1.5) * math.sin(2.1 * i + seed); zs = .5 + .02 * math.sin(1.7 * i); x = A.scene(lake, bx, zs, ro, cfg, g, 50000)
    x = x * (10 ** (u() / 20) * torch.exp(1j * math.radians(5) * u()))[..., None]; x = torch.einsum('mn,nbt->mbt', torch.eye(NP, dtype=C) + (GAP > 0) * .1j * torch.exp(-GAP / 8), x); a, b = int(28 / A.c * A.FS), int(32 / A.c * A.FS); sig = math.sqrt(x[0, 5, a:b].abs().pow(2).quantile(.3).item() / .357 * 10 ** (-cfg['snr'] / 10)); nz = torch.randn(NP, NB, A.NR, dtype=C, generator=g) * sig
    re = ro + math.radians(.1) * torch.randn(1, generator=g, dtype=D).item(); ze = zs + cfg['zerr'] * torch.randn(1, generator=g, dtype=D).item(); sn = torch.sin(TH + re - A.TA); early = POOL[:, None] * sn[None]; idx = A.IT[::2][:, None] + torch.arange(-A.HW, A.HW + 1); curve = (RC[None, None] ** 2 - 2 * RC[None, None] * early[..., None] + POOL[:, None, None] ** 2).sqrt() - RC[None, None] + early[..., None]; out = torch.zeros(len(SH), NB, len(PAIRS) + NP, len(RC), len(TH), dtype=torch.half)
    ii, jj = (torch.tensor(v) for v in zip(*PAIRS))
    for b in range(NB):
        E = torch.exp(-2j * math.pi * (torch.fft.fftfreq(A.NR, dtype=D) * A.FS + A.F[b]) * early[..., None] / A.c); fix = torch.exp(2j * math.pi * A.F[b] / A.c * curve).to(torch.complex64)[..., None] * W; al = lambda v: torch.fft.ifft(torch.fft.fft(v)[:, None] * E)[:, :, idx].to(torch.complex64) * fix; ys, yn = al(x[:, b]), al(nz[:, b])
        for k, s in enumerate(SH):
            y = ys + yn * s ** -.5; y = y / y.abs().pow(2).sum(-1).mean((0, 1))[None, None, :, None].sqrt(); y = y.permute(2, 1, 0, 3); G = (y @ y.mH).real; out[k, b, :len(PAIRS)] = G[:, :, ii, jj].permute(2, 0, 1).half(); out[k, b, len(PAIRS):] = torch.diagonal(G, dim1=-2, dim2=-1).permute(2, 0, 1).half()
    return out, ze, A.truth(lake, bx, zs)[::2], cn
def depth(t, zs): th = torch.asin(((A.Z[None] - zs) / RC[:, None]).clamp(-.03, .9998)); i = ((torch.rad2deg(th) + 2) / .6).clamp(0, len(TH) - 1.001); k = i.long(); f = i - k; r = torch.arange(len(RC))[:, None]; return torch.where((A.Z[None] - zs) < RC[:, None] * .9998, t[r, k] * (1 - f) + t[r, k + 1] * f, torch.tensor(-1e3, dtype=D))
def errors(d, mem):
    S, zs, T, cn = mem; tot = torch.zeros(len(RC), len(TH), dtype=D)
    for b, sh, rx in d:
        if len(rx) < 2: continue
        s = S[sh, b]; e = s[[len(PAIRS) + m for m in rx]].float().sum(0); P = e + 2 * s[[PI[p] for p in itertools.combinations(rx, 2)]].float().sum(0); tot -= A.LOOK * len(rx) * torch.log((1 - P / (len(rx) * e)).clamp(min=3e-3)).double()
    s = depth(tot, zs); return A.Z[s.argmax(1)] - T, A.track(s, J=15, lam=.25) - T
MEM = {}
def save(a): cn, s, i, f = a; torch.save(cache(cn, s, i, 2), f); return f
def points(v): return v['misses_pct'] + .3 * v['worst10_cm'] + .5 * v['typical_cm']
def fit(a):
    d, files = a; r = {}
    for f in files:
        if f not in MEM: MEM[f] = torch.load(f, mmap=True)
        r.setdefault(MEM[f][3], []).append(errors(d, MEM[f])[1])
    return d, {k: A.stats(torch.stack(v)) for k, v in r.items()}
def exam(a): cn, s, i, ds = a; m = cache(cn, s, i, 3); return [(cn, n, *(v.float() for v in errors(d, m))) for n, d in ds]
mk = lambda rows: tuple((KHZ.index(k), SH.index(s), tuple(MM.index(m) for m in rx)) for k, s, rx in rows); same = lambda rx, ks: mk([(k, {1: 1, 2: .5, 3: .25, 4: .25}.get(len(ks), .0833), rx) for k in ks]); PLAN = [0, 6.75, 13, 21.5, 31, 40.5]
NAMED = {'OUR PLAN: 6 receivers, 450': same(PLAN, [450]), 'every receiver, every band': same(MM, KHZ), 'every receiver, only 90': same(MM, [90]), 'every receiver, only 1500': same(MM, [1500]), '2 touching, only 1500': same([0, 1.7], [1500]), '2 touching, every band': same([0, 1.7], KHZ), '2 a foot apart, only 90': same([0, 300], [90]), '2 a foot apart, every band': same([0, 300], KHZ), '2 at 40 mm, deepest + highest only': same([0, 40.5], [90, 1500]), '2 at 40 mm, two neighbors 450 + 570': same([0, 40.5], [450, 570]), '2 at 90 mm, four lowest': same([0, 90], [90, 150, 210, 270]),
 'cluster of 3 plus one a foot away, 4 bands': same([0, 1.7, 3.4, 300], [90, 270, 570, 1050]), 'two tight pairs 21 cm apart, 4 bands': same([0, 1.7, 210, 300], [90, 270, 570, 1050]), 'only far-apart receivers, only low': same([0, 140, 210, 300], [90, 150, 210, 270]), 'only far-apart receivers, only high': same([0, 140, 210, 300], [870, 1050, 1250, 1500]), 'our plan, only 90': same(PLAN, [90]), 'our plan, only 1500': same(PLAN, [1500]), 'our plan, every band': same(PLAN, KHZ),
 'small gaps hear low, big gaps hear high (backward is below)': mk([(150, .25, [0, 13]), (450, .25, [0, 21.5]), (870, .25, [0, 40.5]), (1500, .25, [0, 90])]), 'big gaps hear low, small gaps hear high': mk([(90, .25, [0, 140]), (270, .25, [0, 40.5]), (690, .25, [0, 13]), (1500, .25, [0, 6.75])]), 'no two pairs share a band': mk([(k, .0833, [MM[i], MM[i + 1]]) for i, k in enumerate(KHZ)]), 'same, longest gaps hear lowest': mk([(k, .0833, [MM[12 - i], MM[13 - i]]) for i, k in enumerate(KHZ)]), 'one whisper trio: half the energy at 90, rest high': mk([(90, .5, [0, 40.5, 90]), (870, .25, [0, 40.5, 90]), (1500, .25, [0, 40.5, 90])])}
def rand(r):
    m = r.randint(2, NP); rx = sorted(r.sample(range(NP), m)); style = r.random(); nb = r.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 12]); bands = sorted(r.sample(range(NB), nb)); mix = {1: [0], 2: [1, 1], 3: [1, 2, 2], 4: [2] * 4, 5: [1, 2] + [3] * 3, 6: [2] * 2 + [3] * 4}.get(nb, [3] * nb)[:]; r.shuffle(mix)
    if style < .5: return tuple((b, s, tuple(rx)) for b, s in zip(bands, mix))
    return tuple((b, s, tuple(sorted(r.sample(rx, r.randint(2, m))))) for b, s in zip(bands, mix))
used = lambda d: len({m for _, _, rx in d for m in rx}); say = lambda d: ' + '.join(f"{KHZ[b]}{'' if SH[s] == 1 else ' x%g' % round(SH[s], 2)} on {'/'.join(str(MM[m]) for m in rx)}" for b, s, rx in d)
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); n, tmp = int(sys.argv[2]), sys.argv[3]; os.makedirs(tmp); t0 = time.time(); log = lambda *a: print(*a, f'[{time.time() - t0:.0f} s]', flush=True)
    try:
        with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
            files = list(p.imap_unordered(save, [(cn, s, i, f'{tmp}/{k}-{s}-{i}.pt') for k, cn in enumerate((CALM, HARD)) for s in range(710, 716) for i in range(2)])); log('practice lakes ready'); r = random.Random(11); ds = list({rand(r) for _ in range(n)}); R = dict(p.imap_unordered(fit, [(d, files) for d in ds + list(NAMED.values())], chunksize=4)); sc = {d: sum(points(v) for v in q.values()) / 2 for d, q in R.items()}; log(len(R), 'designs tried')
            T = collections.defaultdict(list); bs = lambda k: '1' if k == 1 else '2' if k == 2 else '3-4' if k < 5 else '5-6' if k < 7 else '8-12'; ms = lambda k: '2' if k == 2 else '3' if k == 3 else '4-5' if k < 6 else '6-8' if k < 9 else '9-14'
            for d in ds: T[ms(used(d)), bs(len(d))].append(sc[d])
            print('penalty points, best / middle design (our plan %.0f). Rows: receivers. Columns: bands' % sc[NAMED['OUR PLAN: 6 receivers, 450']]); cols = ['1', '2', '3-4', '5-6', '8-12']; print('      ', *[f'{c_:>14s}' for c_ in cols])
            for m in ['2', '3', '4-5', '6-8', '9-14']: print(f'{m:6s}', *[f'{min(T[m, c_]):5.0f} /{sorted(T[m, c_])[len(T[m, c_]) // 2]:5.0f} ({len(T[m, c_]):3d})'[:16].rjust(16) if T[m, c_] else ' ' * 16 for c_ in cols])
            pick = {}; order = sorted(ds, key=sc.get)
            for m in (2, 3, 4, 5, 6, 8, 11, 14):
                for j, d in enumerate([d for d in order if used(d) == m][:2]): pick[f'lucky {m} receivers #{j + 1}: ' + say(d)] = d
            fin = list(NAMED.items()) + list(pick.items()); log('final exam'); X = {}
            for out in p.imap_unordered(exam, [(cn, s, i, fin) for s in range(820, 836) for i in range(3) for cn in (CALM, HARD)]):
                for cn, k, a, b in out: X.setdefault((cn, k), []).append((a.clone(), b.clone()))
        O = {}
        for k, d in fin: O[k] = {cn: dict(raw=A.stats(torch.stack([v[0] for v in X[cn, k]])), tracked=A.stats(torch.stack([v[1] for v in X[cn, k]]))) for cn in (CALM, HARD)}
        for k in sorted(O, key=lambda k: sum(points(O[k][cn]['tracked']) for cn in O[k])): v = [O[k][cn]['tracked'] for cn in (CALM, HARD)]; print(f"{sum(map(points, v)) / 2:5.0f} |", ' | '.join(f"{q['typical_cm']:3d}/{q['worst10_cm']:3d} cm {q['misses_pct']:4.1f}%" for q in v), '|', k)
        json.dump(dict(exam=O, random=[(say(d), used(d), len(d), R[d]) for d in order]), open('results/results_weird.json', 'w')); log('DONE')
    finally: shutil.rmtree(tmp)
