"""Strange places to put sonar on a boat. Every part sits at its own spot (sideways, depth) and swings with the boat's roll. Each layout maps the same slice of bottom off the starboard side.
Units at the bow and stern look straight out to the side, so the stern crosses the same slice moments later, with its own roll and heave: modeled as a second look.
Each possible bottom point is tested directly: work out when its echo should reach each part, line the recordings up, and see if they agree. Locally flat bottom assumed. Straight-line sound.
Parts on different mounts have a fixed 2 mm position error nobody knows about. Same total sound energy per slice for every layout. Usage: python boat.py <processes> <lakes>"""
import json, math, os, sys, time, itertools
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mad as A, lake3d as L3, mud
D, C = torch.float64, torch.complex128; c, FS, BW, NR, pi, TA = A.c, A.FS, A.BW, A.NR, math.pi, A.TA; Y = torch.arange(3., 24.1, .35, dtype=D); Z = torch.arange(1.2, 6.2, .03, dtype=D); HW, HN, U = A.HW, A.HN, 8
BAR = [0, .00675, .013, .0215, .031, .0405]; K1, K4, LO = [450e3], [270e3, 330e3, 450e3, 570e3], [90e3, 150e3, 210e3, 270e3]
unit = lambda y, d, n=BAR: [(y - s * math.sin(TA), d + s * math.cos(TA)) for s in n]   # a small bar tilted 30 degrees down
# a layout is a list of looks: (sender spot, groups of receiver spots whose signals are compared, bands, uses the surface)
import random; _r = random.Random(5); SCAT = [(_r.uniform(-1.1, 1.1), _r.uniform(.2, .8)) for _ in range(8)]
LAY = {'one unit, our plan (450 kHz)': [((0, .5), [unit(0, .5)], K1, 0)], 'one unit, 4 bands': [((0, .5), [unit(0, .5)], K4, 0)], 'one unit, 4 bands, + surface as a level': [((0, .5), [unit(0, .5)], K4, 1)],
 'bow + stern, same units': [((0, .5), [unit(0, .5)], K4, 0)] * 2, 'bow low notes + stern high notes': [((0, .5), [unit(0, .5)], LO, 0), ((0, .5), [unit(0, .5)], [570e3, 690e3, 750e3, 870e3], 0)], 'bow shallow (0.3 m) + stern deep (2 m pole)': [((0, .3), [unit(0, .3)], K4, 0), ((0, 2.), [unit(0, 2.)], K4, 0)],
 'port + starboard, both look to starboard': [((-1.2, .5), [unit(-1.2, .5)], K4, 0), ((1.2, .5), [unit(1.2, .5)], K4, 0)], 'send from port, listen on starboard': [((-1.2, .5), [unit(1.2, .5)], K4, 0)], 'send from one, listen on both sides': [((0, .5), [unit(-1.2, .5), unit(1.2, .5)], K4, 0)], 'outrigger 3 m out + one on the boat': [((0, .5), [unit(0, .5)], K4, 0), ((-3., .5), [unit(-3., .5)], K4, 0)],
 'one unit on a 2.5 m pole': [((0, 2.5), [unit(0, 2.5)], K4, 0)], '1 receiver on each side, nothing else': [((0, .5), [[(-1.2, .5), (1.2, .5)]], K4, 0)], '1 receiver shallow, 1 on a 2 m pole': [((0, .5), [[(0, .3), (0, 2.)]], K4, 0)], '8 receivers scattered at random on the hull': [((0, .5), [SCAT], K4, 0)], 'same 8 scattered, low notes only': [((0, .5), [SCAT], LO, 0)], '6 receivers, 10 cm apart down a pole, low notes': [((0, .5), [[(0, .3 + .1 * i) for i in range(6)]], LO, 0)], 'plan unit + 1 stray receiver on the far side': [((0, .5), [unit(0, .5) + [(-1.2, .4)]], K4, 0)]}
CASES = {'calm': dict(A.CASES[list(A.CASES)[0]], roll=1.), 'rough': dict(A.CASES[list(A.CASES)[2]], roll=5.), 'rough, harsh checks': dict(A.CASES[list(A.CASES)[2]], roll=5., harsh=1)}
def place(spots, ro, hv, err=None):  # boat frame to lake: roll about the waterline, then heave
    q = torch.tensor(spots, dtype=D); q = q + err if err is not None else q; return torch.stack([q[:, 0] * math.cos(ro) - q[:, 1] * math.sin(ro), q[:, 1] * math.cos(ro) + q[:, 0] * math.sin(ro) + hv], 1)
def scene(lake, bx, cfg, g, N=34000):
    rn = lambda n: torch.rand(n, generator=g, dtype=D); X = bx + (rn(N) * 2 - 1) * .9; y = .5 + 27 * rn(N); z0 = lake.surface_of_bottom(X, y); e = .02; nx, ny = -(lake.surface_of_bottom(X + e, y) - z0) / e, -(lake.surface_of_bottom(X, y + e) - z0) / e; A0 = torch.randn(N, generator=g, dtype=D); ma = 1.; A0 = A0 * torch.where(mud.patch(lake, X, y), 10 ** (cfg['rock'] / 20), 1.)
    P = torch.stack([X, y, z0 + .01 * torch.randn(N, generator=g, dtype=D)], 1); nrm = torch.stack([nx, ny, torch.ones(N, dtype=D)], 1) / (1 + nx ** 2 + ny ** 2).sqrt()[:, None]; W = [(a, b, 1.5, 1.2) for a, b, *_ in lake.w] if cfg['weeds'] else []; n0 = N
    for a, b, w, ht in W:
        if abs(a - bx) < w + .8: k = 4000; px = bx + (rn(k) * 2 - 1) * .8; py = b + w * (rn(k) * 2 - 1); P = torch.cat([P, torch.stack([px, py, lake.bottom(px, py) - ht * rn(k)], 1)]); A0 = torch.cat([A0, torch.randn(k, generator=g, dtype=D) * .25])
    return P, A0, nrm, W, n0
def listen(lake, sc, bx, tx, rx, bands, ro, cfg, seed):  # echoes at each receiver spot and band
    P, A0, nrm, W, n0 = sc; t3 = torch.tensor([bx, tx[0], tx[1]], dtype=D); v = P - t3; r0 = v.pow(2).sum(1).sqrt(); hr = v[:, 1].clamp(min=.05); amp = A0.clone(); amp[:n0] *= ((v[:n0] * nrm).sum(1) / r0[:n0]).clamp(min=0) / .25; az = torch.atan2(v[:, 0], hr)
    o = torch.argsort(hr[:n0]); el = (v[:n0, 2] / hr[:n0])[o]; b8 = ((P[:n0, 0] - bx + .9) / 1.8 * 12).long().clamp(0, 11)[o]; lit = torch.ones(n0, dtype=torch.bool)
    for k in range(12): j = (b8 == k).nonzero()[:, 0]; lit[j] = el[j] <= torch.cummin(el[j], 0).values + .01
    vis = torch.ones(len(P), dtype=torch.bool); vis[o] = lit; amp = amp * vis * r0.sqrt(); Lw = torch.zeros(len(P), dtype=D)
    if W:
        for s in torch.linspace(.02, .99, 24, dtype=D): q = t3 + v * s; Lw += sum((((q[:, 0] - a) ** 2 + (q[:, 1] - b) ** 2 < w * w) & (q[:, 2] > lake.bottom(q[:, 0], q[:, 1]) - ht)).to(D) for a, b, w, ht in W).clamp(max=1) * r0 / 24
    keep = amp.abs() > 1e-6; P, amp, Lw, az, r0, hr = P[keep], amp[keep], Lw[keep], az[keep], r0[keep], hr[keep]; R3 = torch.cat([torch.full((len(rx), 1), bx, dtype=D), rx], 1); fr = tx[1] / (tx[1] + P[:, 2]); sx, sy = bx + (P[:, 0] - bx) * fr, tx[0] + (P[:, 1] - tx[0]) * fr; eta = cfg['chop'] * (torch.sin(2 * pi * (sx * .6 + sy * .35) + seed) + .5 * torch.sin(2 * pi * (sx * .9 - sy * 1.3) + 2 * seed) + .4 * torch.sin(2 * pi * (sx * 4.1 + sy * 3.3) + 3 * seed)); Pm = P.clone(); Pm[:, 2] = -P[:, 2] + 2 * eta; out = torch.zeros(len(rx), len(bands), NR, dtype=C)
    for tu, ru in itertools.product((0, 1), (0, 1)):
        a, b = (Pm if tu else P), (Pm if ru else P); L1 = (a - t3).pow(2).sum(1).sqrt(); Et = torch.atan2(a[:, 2] - tx[1], hr) + ro - TA; w = cfg['mirror'] ** (tu + ru)
        for m in range(len(rx)):
            d = b - R3[m]; L2 = d.pow(2).sum(1).sqrt(); L = L1 + L2; Er = torch.atan2(d[:, 2], d[:, 1].clamp(min=.05)) + ro - TA; tt = L / c * FS; k0 = tt.floor().long(); x0 = tt - k0; ks = [((k0 + q), x0 - q) for q in range(-2, 4)]; ks = [(i.clamp(0, NR - 1), torch.sinc(x * BW / FS) * torch.cos(pi * x / 7).clamp(min=0) ** 2 * ((i >= 0) & (i < NR))) for i, x in ks]
            for j, f in enumerate(bands):
                lam = c / f; q = amp * w * torch.sinc(.15 / lam * torch.sin(az)) ** 2 * (torch.sinc(1.6e-3 / lam * torch.sin(Et)) * torch.sinc(1.4e-3 / lam * torch.sin(Er))).abs() / (L1 * L2) * 10 ** (-(.22e-6 * (f / 1e3) ** 2 * L + 8 * (f / 450e3) * Lw) / 20) * torch.exp(-2j * pi * f / c * L)
                for i, s in ks: out[m, j].index_add_(0, i, q * s)
    return out
OFF = torch.arange(-HW, HW + 1, dtype=D)
def up8(x): n = x.shape[-1]; V = torch.fft.fft(x); H = torch.zeros(*x.shape[:-1], n * U, dtype=C); H[..., :n // 2] = V[..., :n // 2]; H[..., -(n // 2):] = V[..., -(n // 2):]; return torch.fft.ifft(H) * U
def score(x8, tx, rx, groups, bands, surf):  # x8 upsampled; returns a score per (y, z)
    tot = torch.zeros(len(Y), len(Z), dtype=D); yc, zc = Y[:, None, None], Z[None, :, None]; Rr = ((yc - tx[0]) ** 2 + (zc - tx[1]) ** 2).sqrt(); yk = yc + OFF * c / 2 / FS * Rr / (yc - tx[0]); dz = zc - tx[1]; La = ((yk - tx[0]) ** 2 + dz ** 2).sqrt(); wn = (HN / HN.sum())
    for gr in groups:
        M = len(gr); acc = [torch.zeros(len(Y), len(Z), len(OFF), dtype=torch.complex64) for _ in bands]; e = [0.] * len(bands)
        for m in gr:
            L = La + ((yk - rx[m, 0]) ** 2 + (zc - rx[m, 1]) ** 2).sqrt(); i = (L / c * FS * U).round().long().clamp(0, NR * U - 1)
            for j, f in enumerate(bands): s = x8[m, j][i]; acc[j] += (s * torch.exp(2j * pi * f / c * L)).to(torch.complex64); e[j] = e[j] + (s.abs() ** 2 * wn).sum(-1)
        for j in range(len(bands)): tot -= A.LOOK * M * torch.log((1 - ((acc[j].abs() ** 2).to(D) * wn).sum(-1) / (M * e[j] + 1e-30)).clamp(min=3e-3))
    if surf:
        num = ea = eb = 0.; m = groups[0][0]; Ld = La + ((yk - rx[m, 0]) ** 2 + (zc - rx[m, 1]) ** 2).sqrt(); Lb = La + ((yk - rx[m, 0]) ** 2 + (zc + rx[m, 1]) ** 2).sqrt(); i, k = ((L / c * FS * U).round().long().clamp(0, NR * U - 1) for L in (Ld, Lb))
        for j, f in enumerate(bands): a, b = x8[m, j][i], x8[m, j][k]; p = (a.abs() ** 2 * wn).sum(-1); g = 1 / (p + 1e-30); num = num - ((a * b.conj() * torch.exp(2j * pi * f / c * (Ld - Lb))).real * wn).sum(-1) * g; ea = ea + p * g; eb = eb + (b.abs() ** 2 * wn).sum(-1) * g
        tot -= .5 * A.LOOK * len(bands) * torch.log(1 - (num / (ea * eb).sqrt()).clamp(0, .97) ** 2) * (Y[:, None] > 10)
    return tot
def track(s, lam=.3, J=8):
    s = (s - s.amax(1, keepdim=True)).clamp(min=-25); v = s[0]; B = []; pen = lam * torch.arange(-J, J + 1).to(D).abs()
    for k in range(1, len(s)): m, a = (torch.nn.functional.pad(v, (J, J), value=-1e9).unfold(0, 2 * J + 1, 1) - pen).max(1); B.append(a); v = m + s[k]
    best = v.max().item(); i = int(v.argmax()); path = [i]
    for a in reversed(B): i = min(max(i + int(a[i]) - J, 0), len(Z) - 1); path.append(i)
    return Z[torch.tensor(path[::-1])], best
GRID = [-1.5, -1., -.5, 0., .5, 1., 1.5]
def job(a):
    cn, seed, name = a; cfg = CASES[cn]; lake = L3.Lake(seed, 4., 'hump'); rr = random.Random(seed); beta = rr.choice([-1, 1]) * rr.uniform(.6, 1.2); g = L3.G(seed * 7 + 1); ge = L3.G(seed + 3); looks = LAY[name]; NP = 3; S = {b: [] for b in GRID + ['good']}; T = []
    mounts = [[torch.randn(1, 2, generator=ge, dtype=D) * .002 * (1 if gi or name.startswith(('1 ', '8', 'same', 'send')) else 0) for gi in range(len(lk[1]))] for lk in looks]; loose = name.startswith(('1 ', '8', 'same')); stray = 'stray' in name
    for p in range(NP):
        bx = 4 + 11 * p; T.append(lake.bottom(torch.full_like(Y, bx), Y)); H = cfg.get('harsh', 0); sc = scene(lake, bx, cfg, L3.G(seed * 10 + p), 68000 if H else 34000); acc = {b: 0. for b in S}
        for li, (txs, groups, bands, surf) in enumerate(looks):
            ph = 1.9 * p + 2.3 * li + seed; ro = math.radians(cfg['roll']) * math.sin(ph); hv = .01 * cfg['roll'] * math.sin(1.7 * ph); spots = [q for gr in groups for q in gr]; err = torch.cat([(torch.randn(len(gr), 2, generator=ge, dtype=D) * .002 if loose and p == 0 and li == 0 and False else mounts[li][gi].expand(len(gr), 2)) for gi, gr in enumerate(groups)])
            if loose or stray: e2 = torch.randn(len(spots), 2, generator=L3.G(seed + 50), dtype=D) * .002; err = e2 if loose else torch.cat([err[:-1], e2[-1:]])
            tx, rx = place([txs], ro, hv)[0].tolist(), place(spots, ro, hv, err); x = listen(lake, sc, bx, tx, rx, bands, ro, cfg, seed + p + li); nb = len(bands); gg = L3.G(seed + 5 + li); u = torch.rand(*x.shape[:2], 2, generator=gg, dtype=D) * 2 - 1; x = x * (10 ** ((1.5 if H else 1) * u[..., 0] / 20) * torch.exp(1j * math.radians(8 if H else 5) * u[..., 1]))[..., None]
            ref = REF.get((cn, seed, p)) or REF.setdefault((cn, seed, p), listen(lake, sc, bx, [0., .5], torch.tensor([[0., .5]], dtype=D), K1, 0., cfg, 0)[0, 0][int(28 / c * FS):int(32 / c * FS)].abs().pow(2).quantile(.3).item() / .357); x8 = up8(x + torch.randn(x.shape, dtype=C, generator=g) * math.sqrt(ref * 10 ** (-cfg['snr'] / 10) * nb * len(looks))); n = 0; G = []
            for gr in groups: G.append(list(range(n, n + len(gr)))); n += len(gr)
            jit = .1 * torch.randn(1, generator=g, dtype=D).item()
            for b in S: rg = ro + math.radians(jit + (0 if b == 'good' else b - beta)); acc[b] = acc[b] + score(x8, place([txs], rg, hv)[0].tolist(), place(spots, rg, hv), G, bands, surf)
        for b in S: S[b].append(acc[b])
    res = {b: [track(s) for s in v] for b, v in S.items()}; tot = {b: sum(q[1] for q in res[b]) for b in GRID}; best = max(tot, key=tot.get); err = lambda b: torch.stack([q[0] - t for q, t in zip(res[b], T)]).float(); return cn, name, err('good'), err(0.), err(best), abs(best - beta)
REF = {}
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); R = {}; t0 = time.time(); jobs = [(cn, s, n) for s in range(900, 900 + int(sys.argv[2])) for cn in CASES for n in LAY]
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for k, (cn, n, *e) in enumerate(p.imap_unordered(job, jobs)): R.setdefault((cn, n), []).append([v.clone() if torch.is_tensor(v) else v for v in e])
    O = {}
    for cn in CASES:
        print('==', cn, f'{time.time() - t0:.0f} s | good tilt sensor | tilt sensor off by about 1 degree | same, but the layout works out its own tilt')
        for n in LAY: q = list(zip(*R[cn, n])); r = O[cn + ' | ' + n] = dict(good=A.stats(torch.stack(q[0])), bad=A.stats(torch.stack(q[1])), solved=A.stats(torch.stack(q[2])), tilt_left_deg=round(sorted(q[3])[len(q[3]) // 2], 2)); print(f'  {n:50s}', *[f"{v['typical_cm']:3d}/{v['worst10_cm']:3d} cm {v['misses_pct']:4.1f}% |" for v in (r['good'], r['bad'], r['solved'])], 'tilt left', r['tilt_left_deg'])
    json.dump(O, open('results/results_boat.json', 'w'), indent=1); print('DONE')
