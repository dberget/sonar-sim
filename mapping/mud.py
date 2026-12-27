"""Gemini's last objection: weak mud, loud rock at the same range, dense weeds that swallow sound, noise, real stave height, and a real foam visor. Counts big misses."""
import json, math, os, sys, time, itertools
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import consumer as C
D, Cx, TA = torch.float64, torch.complex128, C.TA; LM = C.LM; MM = 1e-3; CFG = {}
LAY = {'Navico patent, 2 receivers': ([0, LM / 2], 'phase'), '3 close together': ([i * .6 * LM for i in range(3)], 'mvdr'), '6 close together': ([i * .6 * LM for i in range(6)], 'mvdr'), '6 graded over 22 mm': ([0, 2.0, 4.6, 8.6, 14.6, 22.0], 'delay'), '6 spread over 40 mm (ChatGPT)': (C.CG['6x40.5'], 'delay'), 'EdgeTech manual, 10 receivers': ([i * LM / 2 for i in range(10)], 'mvdr')}
B = dict(gain=1.0, phase=5., cross=.1, mirror=-.98, visor=.02, rock=15., weeds=True, snr=20.)
CASES = {'mud + rocks + weeds, strong signal, 20 mm visor': (B, .05, 3., .3), 'same, weak signal (10 dB on mud at 15 m)': (B | dict(snr=10.), .05, 3., .3), 'same, very weak signal (3 dB)': (B | dict(snr=3.), .05, 3., .3), 'strong signal, no visor': (B | dict(visor=0.), .05, 3., .3)}
def visor(a, L):  # knife-edge loss for a ray 'a' radians above the visor line
    if not L: return torch.ones_like(a)
    v = a * math.sqrt(2 * L * 1000 / LM); J = 6.9 + 20 * torch.log10((((v - .1) ** 2 + 1).sqrt() + v - .1).clamp(min=1e-6)); return 10 ** (-torch.where(v > -.78, J.clamp(0, 40), torch.zeros_like(J)) / 20)
def patch(lake, x, y):  # rock beds: three oval patches per lake, plus every boulder
    r = torch.zeros_like(x, dtype=torch.bool)
    for a, b, w, _ in lake.h: r |= ((x - a) / 2.5) ** 2 + ((y - b) / 1.5) ** 2 < 1
    for a, b, w in lake.b: r |= (x - a) ** 2 + (y - b) ** 2 < w * w
    return r
def ping(lake, bx, by, bz, roll, yaw, chop, g, N=36000, *, row_pattern=None, path_sink=None):
    import lake3d as L3; M = L3.M; S = L3.STAVE; lam, c, F0, FS, NR, BW = L3.LAM, L3.c, L3.F0, L3.FS, L3.NR, L3.BW; half = math.radians(1.6); rn = lambda n: torch.rand(n, generator=g, dtype=D)
    R = 1.5 + 28 * rn(N); phi = (rn(N) * 2 - 1) * half; q = .006; X, Y = ((bx + R * torch.sin(phi + yaw)) / q).round() * q, ((by + R * torch.cos(phi + yaw)) / q).round() * q; h = torch.sin(X * 12989.8 + Y * 78233.1) * 43758.5; h = h - h.floor(); h2 = torch.sin(X * 39346.1 + Y * 11135.2) * 24634.6; h2 = h2 - h2.floor(); tex = (-2 * torch.log(h.clamp(1e-9, 1))).sqrt() * torch.cos(2 * math.pi * h2)
    Z = lake.surface_of_bottom(X, Y); e = .02; nx, ny = -(lake.surface_of_bottom(X + e, Y) - Z) / e, -(lake.surface_of_bottom(X, Y + e) - Z) / e; Z = Z + .01 * (h - .5) * 3; dx, dy, dz = X - bx, Y - by, Z - bz; R = (dx ** 2 + dy ** 2).sqrt(); r = (R ** 2 + dz ** 2).sqrt(); graz = ((dx * nx + dy * ny + dz) / r / (1 + nx ** 2 + ny ** 2).sqrt()).clamp(min=0)
    o = torch.argsort(R); el = (dz / R)[o]; bins = ((phi[o] + half) / (2 * half) * 8).long().clamp(0, 7); lit = torch.ones(N, dtype=torch.bool)
    for k in range(8): j = (bins == k).nonzero()[:, 0]; lit[j] = el[j] <= torch.cummin(el[j], 0).values + .01
    vis = torch.zeros(N, dtype=torch.bool); vis[o] = lit; A = graz * R.sqrt() * vis * tex * torch.where(patch(lake, X, Y), 10 ** (CFG['rock'] / 20), 1.); P = torch.stack([X, Y, Z], 1); mudA = A.abs().pow(2).mean().sqrt()
    if CFG['weeds']:
        W = [(a, b, 1.5, 1.2) for a, b, *_ in lake.w]; ins = lambda x, y, z: sum((((x - a) ** 2 + (y - b) ** 2 < w * w) & (z > lake.bottom(x, y) - ht)).to(D) for a, b, w, ht in W).clamp(max=1); t = torch.linspace(.02, .99, 40, dtype=D)
        for a, b, w, ht in W:
            if abs(a - bx) < w + .8: k = 6000; px = bx + (rn(k) * 2 - 1) * .8; py = b + w * (rn(k) * 2 - 1); pz = lake.bottom(px, py) - ht * rn(k); P = torch.cat([P, torch.stack([px, py, pz], 1)]); A = torch.cat([A, torch.randn(k, generator=g, dtype=D) * mudA * 1.0])
        v0 = torch.tensor([bx, by, bz], dtype=D); Lw = torch.zeros(len(P), dtype=D)
        for s in t: p_ = v0 + (P - v0) * s; Lw += ins(p_[:, 0], p_[:, 1], p_[:, 2]) * (P - v0).pow(2).sum(1).sqrt() / len(t)
        A = A * 10 ** (-4. * 2 * Lw / 20)  # 4 dB per metre each way through the weeds
    b0 = torch.tensor([bx, by, bz], dtype=D); v = P - b0; hr = (v[:, 0] ** 2 + v[:, 1] ** 2).sqrt(); az = torch.atan2(v[:, 0], v[:, 1]) - yaw; up = torch.stack([torch.zeros(M, dtype=D), S * math.sin(roll - TA), S * math.cos(roll - TA)], 1); bar = torch.sinc(L3.SZ / 3 / lam * torch.sin(az)) ** 2
    tx = lambda E: torch.sinc(2.5 * MM / lam * torch.sin(E + roll - TA)).abs() * visor(-(E + roll), CFG['visor']); rx = lambda E: torch.sinc(1.6 * MM / lam * torch.sin(E + roll - TA)).abs() * visor(-(E + roll), CFG['visor'])
    frac = bz / (bz + P[:, 2]); sx, sy = bx + v[:, 0] * frac, by + v[:, 1] * frac; eta = (chop or 0) * (torch.sin(2 * math.pi * (sx * .6 + sy * .35) - 3.3 * bx) + .5 * torch.sin(2 * math.pi * (sx * .9 - sy * 1.3) - 5. * bx)); Pm = P.clone(); Pm[:, 2] = -P[:, 2] + 2 * eta
    leg = lambda m, off: ((Pm if m else P) - b0 - off).pow(2).sum(1).sqrt(); ang = lambda m: torch.atan2((Pm if m else P)[:, 2] - bz, hr); zero = torch.zeros(3, dtype=D); rt = (v ** 2).sum(1).sqrt(); out = torch.zeros(M, NR, dtype=Cx); rs = CFG['mirror']; keep = A.abs() > 1e-6 * mudA
    # Optional per-row two-way along-track response for segmented-array tests.
    if row_pattern is not None:
        pattern = row_pattern(az[keep], lam)
        bar = 1.
    for tu, ru, w in ((0, 0, 1.), (0, 1, rs), (1, 0, rs), (1, 1, rs * rs)):
        L1 = leg(tu, zero); a0 = (A * w * bar * tx(ang(tu)) * rx(ang(ru)) / (L1 * rt))[keep]; L1 = L1[keep]
        for m in range(M):
            Lp = L1 + leg(ru, up[m])[keep]; tt = Lp / c * FS; k = tt.floor().long(); fr = tt - k; ph = a0 * torch.exp(-2j * math.pi * F0 / c * Lp)
            if row_pattern is not None: ph = ph * pattern[m]
            if path_sink is not None:
                # Absolute-pressure simulations supply their own pulse, receiver and noise.
                path_sink(m, Lp, ph * math.sqrt(28 * 2 * half / N))
                continue
            for qq in range(-3, 5): i = k + qq; ok = (i >= 0) & (i < NR); x = fr - qq; out[m].index_add_(0, i[ok], (ph * torch.sinc(x * BW / FS) * torch.cos(math.pi * x / 9).clamp(min=0) ** 2)[ok])
    if path_sink is not None: return
    gg = C.torch.Generator().manual_seed(int(lake.h[0][0] * 1e4)); u = lambda: torch.rand(M, generator=gg, dtype=D) * 2 - 1; out = out * (10 ** (CFG['gain'] * u() / 20) * torch.exp(1j * math.pi / 180 * CFG['phase'] * u()))[:, None]; J = torch.eye(M, dtype=Cx) + CFG['cross'] * torch.exp(torch.tensor(1j * math.radians(55.))) * (torch.diag(torch.ones(M - 1), 1) + torch.diag(torch.ones(M - 1), -1)).to(Cx); out = J @ out
    a, b = int(14 * 2 / c * FS), int(16 * 2 / c * FS); ref = out[:, a:b].abs().pow(2).quantile(.3) / .357  # typical mud level near 15 m, ignoring the loud rock
    return out + (ref * 10 ** (-CFG['snr'] / 10)).sqrt() * torch.randn(M, NR, dtype=Cx, generator=g)
def job(a):
    cn, ln, seed = a; import lake3d as L3; torch.set_num_threads(1); cfg, chop, ra, rerr = CASES[cn]; CFG.clear(); CFG.update(cfg); mm, how = LAY[ln]; L3.STAVE = torch.tensor(mm, dtype=D) / 1000; L3.M = len(mm); L3.ping, L3.angles, L3.Q = ping, C.est, True; L3.METHODS.clear(); L3.METHODS['m'] = ('beam', how, 0); o, T, Ln = L3.one_pass(seed, 4., 'hump', chop, 1., ra, rerr); return cn, ln, o['m'], T, Ln
def show(E, T, Ln):
    import lake3d as L3; ok = ~torch.isnan(E); e = (E - T).abs() * 100; st = (Ln - T).abs() > .4; q = lambda v, p=.5: round(torch.quantile(v, p).item()) if len(v) else None; far = (L3.gy >= 12)[None].expand_as(E); return dict(covered_pct=round(ok.double().mean().item() * 100), err_cm=q(e[ok]), far_cm=q(e[ok & far]), structure_cm=q(e[ok & st]), worst10_cm=q(e[ok], .9), big_misses_pct=round((e[ok] > 50).double().mean().item() * 100, 1))
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); seeds = range(200, 200 + int(sys.argv[2])); R = {}; O = {}; t0 = time.time(); cs = list(CASES)
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for cn in cs:
            for c_, ln, E, T, Ln in p.imap_unordered(job, list(itertools.product([cn], LAY, seeds))): R.setdefault((c_, ln), []).append((E.clone(), T.clone(), Ln.clone()))
            print('==', cn, round(time.time() - t0), 's', flush=True)
            for ln in LAY: E, T, Ln = (torch.stack(x) for x in zip(*R[cn, ln])); O[cn + ' | ' + ln] = show(E, T, Ln); print(f'   {ln:32s}', O[cn + ' | ' + ln], flush=True)
            print('   depth line under the boat only  ', show(Ln, T, Ln), flush=True); json.dump(O, open('results_mud.json', 'w'), indent=1)
    print('DONE')
