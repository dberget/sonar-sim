"""Far-out ideas on the same lakes: many frequencies at once, the surface used as an antenna, and one receiver that tells direction by pitch.
Eleven 60 kHz bands, 270 to 870 kHz, from one set of scatterers. Every idea is turned into the same thing, a score for each possible depth at each range, so they can be compared and added.
Every method gets the SAME total sound energy: using 11 bands means a tenth of the signal in each. Straight-line sound. Usage: python mad.py <processes> <lakes> [first seed]"""
import math, os, sys, time, json, itertools
os.environ['OMP_NUM_THREADS'] = '1'
import torch, torch.nn.functional as Fn; torch.set_num_threads(1)
import lake3d as L3, mud
D, C = torch.float64, torch.complex128; c = 1480.; FS = 120e3; BW = 60e3; NR = int(2 * 29 / c * FS); TA = math.radians(30); pi = math.pi
F = [(270 + 60 * i) * 1e3 for i in range(11)]; S6 = torch.tensor([0, 6.75, 13, 21.5, 31, 40.5], dtype=D) / 1e3; Z = torch.arange(1., 6.5, .02, dtype=D); RC = torch.arange(3., 26., .15, dtype=D)
HALF, WED, EXTRA = 1.6, 8, 2; GB = torch.Generator().manual_seed(3); BL = torch.arange(32, dtype=D) * 3.4e-3, torch.arange(32, dtype=D) * 1.14 * 3.4e-3 / c; MK = torch.arange(20, dtype=D) * 2e-3, torch.rand(20, generator=GB, dtype=D) * 3e-6
def AF(which, f, psi): s, tau = which; return torch.exp(2j * pi * f * (torch.sin(psi)[..., None] * s / c - tau)).sum(-1) / math.sqrt(len(s))   # tilted-delay bar ("blazed"), or a bar behind a random plastic mask
CASES = {'glassy water, flawed receivers': dict(mirror=-.98, chop=0., rock=0., weeds=False, snr=20., zerr=.003), 'same, 3 mm ripples': dict(mirror=-.98, chop=.003, rock=0., weeds=False, snr=20., zerr=.003), 'weak mud, rocks, weeds, 5 cm waves': dict(mirror=-.98, chop=.05, rock=15., weeds=True, snr=10., zerr=.02)}
def scene(lake, bx, bz, roll, cfg, g, N=30000):
    """Clean echoes for [receiver 0-5, blazed bar, masked bar] x band x time."""
    rn = lambda n: torch.rand(n, generator=g, dtype=D); half = math.radians(HALF); R = 1.5 + 27 * rn(N); phi = (rn(N) * 2 - 1) * half; X, Y = bx + R * torch.sin(phi), R * torch.cos(phi); Zb = lake.surface_of_bottom(X, Y); e = .02
    nx, ny = -(lake.surface_of_bottom(X + e, Y) - Zb) / e, -(lake.surface_of_bottom(X, Y + e) - Zb) / e; Zb = Zb + .01 * torch.randn(N, generator=g, dtype=D); dx, dz = X - bx, Zb - bz; r = (R ** 2 + dz ** 2).sqrt(); graz = ((dx * nx + Y * ny + dz) / r / (1 + nx ** 2 + ny ** 2).sqrt()).clamp(min=0)
    o = torch.argsort(R); el = (dz / R)[o]; bins = ((phi[o] + half) / (2 * half) * WED).long().clamp(0, WED - 1); lit = torch.ones(N, dtype=torch.bool)
    for k in range(WED): j = (bins == k).nonzero()[:, 0]; lit[j] = el[j] <= torch.cummin(el[j], 0).values + .01
    vis = torch.zeros(N, dtype=torch.bool); vis[o] = lit; A = graz * R.sqrt() * vis * torch.randn(N, generator=g, dtype=D); ma = A.abs().pow(2).mean().sqrt(); A = A * torch.where(mud.patch(lake, X, Y), 10 ** (cfg['rock'] / 20), 1.); P = torch.stack([X, Y, Zb], 1); Lw = torch.zeros(N, dtype=D)
    if cfg['weeds']:
        W = [(a, b, 1.5, 1.2) for a, b, *_ in lake.w]; b0 = torch.tensor([bx, 0., bz], dtype=D)
        for a, b, w, ht in W:
            if abs(a - bx) < w + .8: k = 5000; px = bx + (rn(k) * 2 - 1) * .8; py = b + w * (rn(k) * 2 - 1); P = torch.cat([P, torch.stack([px, py, lake.bottom(px, py) - ht * rn(k)], 1)]); A = torch.cat([A, torch.randn(k, generator=g, dtype=D) * ma])
        Lw = torch.zeros(len(P), dtype=D); V = P - b0
        for s in torch.linspace(.02, .99, 30, dtype=D): q = b0 + V * s; Lw += sum((((q[:, 0] - a) ** 2 + (q[:, 1] - b) ** 2 < w * w) & (q[:, 2] > lake.bottom(q[:, 0], q[:, 1]) - ht)).to(D) for a, b, w, ht in W).clamp(max=1) * V.pow(2).sum(1).sqrt() / 30
    keep = A.abs() > 1e-6 * ma; P, A, Lw = P[keep], A[keep], Lw[keep]; b0 = torch.tensor([bx, 0., bz], dtype=D); v = P - b0; hr = (v[:, 0] ** 2 + v[:, 1] ** 2).sqrt(); az = torch.atan2(v[:, 0], v[:, 1]); rt = v.pow(2).sum(1).sqrt()
    fr = bz / (bz + P[:, 2]); sx, sy = bx + v[:, 0] * fr, v[:, 1] * fr; eta = cfg['chop'] * (torch.sin(2 * pi * (sx * .6 + sy * .35) - 3.3 * bx) + .5 * torch.sin(2 * pi * (sx * .9 - sy * 1.3) - 5. * bx) + .4 * torch.sin(2 * pi * (sx * 4.1 + sy * 3.3) + 9 * bx)); Pm = P.clone(); Pm[:, 2] = -P[:, 2] + 2 * eta
    up = torch.stack([torch.zeros(len(S6), dtype=D), S6 * math.sin(roll - TA), S6 * math.cos(roll - TA)], 1); NM = len(S6); out = torch.zeros(NM + EXTRA, len(F), NR, dtype=C)
    for tu, ru in itertools.product((0, 1), (0, 1)):
        w = cfg['mirror'] ** (tu + ru); L1 = ((Pm if tu else P) - b0).pow(2).sum(1).sqrt(); Et, Er = (torch.atan2((Pm if q else P)[:, 2] - bz, hr) for q in (tu, ru)); legs = [((Pm if ru else P) - b0 - u).pow(2).sum(1).sqrt() for u in up]
        for ch in range(NM + EXTRA):
            L = L1 + legs[ch if ch < NM else 0]; tt = L / c * FS; k0 = tt.floor().long(); x0 = tt - k0; ks = [(k0 + q, x0 - q) for q in range(-3, 5)]; ks = [(i.clamp(0, NR - 1), torch.sinc(x * BW / FS) * torch.cos(pi * x / 9).clamp(min=0) ** 2 * ((i >= 0) & (i < NR))) for i, x in ks]
            for b, f in enumerate(F):
                lam = c / f; amp = A * w * torch.sinc(.15 / lam * torch.sin(az)) ** 2 * torch.sinc(1.6e-3 / lam * torch.sin(Et + roll - TA)).abs() * (torch.sinc(1.4e-3 / lam * torch.sin(Er + roll - TA)).abs()) / (L1 * rt) * 10 ** (-(.22e-6 * (f / 1e3) ** 2 * L + 8. * (f / 450e3) * Lw) / 20); ph = amp * torch.exp(-2j * pi * f / c * L)
                if cfg.get('visor'): ph = ph * mud.visor(-(Et + roll), cfg['visor'] * f / 450e3) * mud.visor(-(Er + roll), cfg['visor'] * f / 450e3)
                if ch >= NM: ph = ph * AF((BL, MK)[ch - NM], f, Er + roll - TA)
                for i, s in ks: out[ch, b].index_add_(0, i, ph * s)
    return out
HW = 13; HN = torch.hann_window(2 * HW + 1, dtype=D); LOOK = float(HN.sum() ** 2 / (HN ** 2).sum()) * BW / FS; smooth = lambda v: Fn.conv1d(v.reshape(-1, 1, v.shape[-1]), HN[None, None], padding=HW).reshape(v.shape)
IT = (2 * RC / c * FS).round().long()
def shifted(x, d):  # x delayed by d samples, through the spectrum
    n = x.shape[-1]; return torch.fft.ifft(torch.fft.fft(x) * torch.exp(-2j * pi * torch.fft.fftfreq(n, dtype=D) * d))
TH = torch.deg2rad(torch.arange(-2., 89., .3, dtype=D)); NT = len(TH)
def to_depth(score, zs): th = torch.asin(((Z[None] - zs) / RC[:, None]).clamp(-.03, .9998)); i = ((torch.rad2deg(th) + 2) / .3).clamp(0, NT - 1.001); k = i.long(); f = i - k; r = torch.arange(len(RC))[:, None]; s = score[r, k] * (1 - f) + score[r, k + 1] * f; return torch.where((Z[None] - zs) < RC[:, None] * .9998, s, torch.tensor(-1e3, dtype=D))
def array(x, rows, bands, roll, zs):  # how well one direction explains every receiver in every band
    tot = torch.zeros(len(RC), NT, dtype=D); sh = S6[rows, None] * torch.sin(TH + roll - TA)[None] / c  # seconds early
    for b in bands:
        X = torch.fft.fft(x[rows, b]); w = 2 * pi * (torch.fft.fftfreq(NR, dtype=D) * FS + F[b]); y = torch.zeros(NT, NR, dtype=C)
        for m in range(len(rows)): y += X[m] * torch.exp(-1j * w[None] * sh[m][:, None])
        y = smooth(torch.fft.ifft(y).abs() ** 2)[:, IT].T; e = smooth((x[rows, b].abs() ** 2).sum(0))[IT][:, None]; tot -= LOOK * len(rows) * torch.log((1 - y / (len(rows) * e)).clamp(min=3e-3))
    return to_depth(tot, zs)
def mirror(x, bands, zs, rows=(0,)):  # the bounced echo is a late, flipped copy of the direct one; how late tells the depth
    y = torch.sqrt((RC[:, None] ** 2 - (Z[None] - zs) ** 2).clamp(min=0)); dl = (y ** 2 + (Z[None] + zs) ** 2).sqrt() - RC[:, None]; off = torch.arange(-HW, HW + 1); num = torch.zeros(len(RC), len(Z), dtype=D); ea = num.clone(); eb = num.clone(); U = 8
    slope = dl / RC[:, None]; base = (IT[:, None, None] + off).clamp(0, NR - 1); pos = (2 * RC[:, None, None] / c * FS).round() + off + (dl[..., None] - slope[..., None] * off * c / 2 / FS) / c * FS; pi_ = (pos * U).round().long().clamp(0, NR * U - 1); dd = (pos - (IT[:, None, None] + off)) / FS
    for m in rows:
        for b in bands:
            v = x[m, b]; V = torch.fft.fft(v); H = torch.zeros(NR * U, dtype=C); h = NR // 2; H[:h] = V[:h]; H[-h:] = V[-h:]; u = torch.fft.ifft(H) * U; a = v[base]; q = u[pi_] * torch.exp(2j * pi * F[b] * dd); g = 1 / (smooth(v.abs() ** 2)[IT][:, None] + 1e-30)
            num -= ((a * q.conj()).real * HN).sum(-1) * g; ea = ea + ((a.abs() ** 2) * HN).sum(-1) * g; eb = eb + ((q.abs() ** 2) * HN).sum(-1) * g
    rho = (num / (ea * eb).sqrt()).clamp(0, .97); return -LOOK * len(bands) * torch.log(1 - rho ** 2)
def pitch(x, which, ch, bands, roll, zs, nv):  # one channel: which pitches are loud tells the direction
    p = torch.stack([smooth(x[ch, b].abs() ** 2)[IT] / HN.sum() for b in bands]); geo = torch.stack([10 ** (-2 * .22e-6 * (F[b] / 1e3) ** 2 * 2 * RC / 20) for b in bands]); G = torch.stack([AF(which, F[b], TH + roll - TA).abs() ** 2 for b in bands])[:, None] * geo[..., None]; pn = p[..., None]; s = ((pn - nv).clamp(min=0).sum(0) / G.sum(0))
    for _ in range(4): q = s * G + nv; s = s * ((G * pn / q ** 2).sum(0) / (G / q).sum(0)).sqrt()
    q = s * G + nv; return to_depth(-LOOK * (torch.log(q) + pn / q).sum(0), zs)
def track(s, lam=.35, J=8):  # smoothest believable bottom through the scores
    s = s - s.amax(1, keepdim=True); s = s.clamp(min=-25); n = len(Z); v = s[0]; B = []; sh = torch.arange(-J, J + 1); pen = lam * sh.to(D).abs()
    for k in range(1, len(s)): pad = Fn.pad(v, (J, J), value=-1e9).unfold(0, 2 * J + 1, 1) - pen; m, a = pad.max(1); B.append(a); v = m + s[k]
    i = int(v.argmax()); path = [i]
    for a in reversed(B): i = min(max(i + int(a[i]) - J, 0), n - 1); path.append(i)
    return Z[torch.tensor(path[::-1])]
ALL = list(range(11)); B1, B2, B4 = [3], [3, 4], [0, 3, 6, 9]
def methods(x, nz, sig, roll, zs):
    Y = lambda bands: x + nz * sig * math.sqrt(len(bands)); o = {}; A = lambda r, b: array(Y(b), r, b, roll, zs)
    o['2 receivers close, 1 band'] = A([0, 1], B1); o['2 receivers wide, 1 band'] = A([0, 5], B1); o['6 receivers, 1 band (our plan)'] = A([0, 1, 2, 3, 4, 5], B1)
    o['2 receivers close, 11 bands'] = A([0, 1], ALL); o['2 receivers wide, 2 bands'] = A([0, 5], B2); o['2 receivers wide, 11 bands'] = A([0, 5], ALL); o['3 receivers, 4 bands'] = A([0, 2, 5], B4); o['3 receivers, 11 bands'] = A([0, 2, 5], ALL); o['6 receivers, 4 bands'] = A([0, 1, 2, 3, 4, 5], B4); o['6 receivers, 11 bands'] = A([0, 1, 2, 3, 4, 5], ALL)
    o['1 receiver + surface as antenna, 1 band'] = mirror(Y(B1), B1, zs); o['1 receiver + surface as antenna, 11 bands'] = mirror(Y(ALL), ALL, zs); o['1 pitch-steered bar, 11 bands'] = pitch(Y(ALL), BL, 6, ALL, roll, zs, sig ** 2 * 11); o['1 bar behind a random mask, 11 bands'] = pitch(Y(ALL), MK, 7, ALL, roll, zs, sig ** 2 * 11)
    o['2 wide + surface, 11 bands'] = o['2 receivers wide, 11 bands'] + o['1 receiver + surface as antenna, 11 bands']; o['6 receivers + surface, 11 bands'] = o['6 receivers, 11 bands'] + o['1 receiver + surface as antenna, 11 bands']; return o
def truth(lake, bx, zs): y = torch.linspace(.2, 28, 6000, dtype=D); z = lake.bottom(torch.full_like(y, bx), y); r = torch.cummax((y ** 2 + (z - zs) ** 2).sqrt(), 0).values; return z[torch.searchsorted(r, RC).clamp(max=5999)]
def job(a):
    cn, seed, NP = a; torch.set_num_threads(1); cfg = CASES[cn]; lake = L3.Lake(seed, 4., 'hump'); g = L3.G(seed + 991); res = []; gg = L3.G(seed + 5); u = lambda *s: torch.rand(*s, generator=gg, dtype=D) * 2 - 1
    flaw = 10 ** (u(8, 11) / 20) * torch.exp(1j * math.radians(5) * u(8, 11)); flaw[6:] = 10 ** (u(2, 11) / 20)
    for i in range(NP):
        bx = 2 + 26 * i / max(1, NP - 1); roll = math.radians(1.5) * math.sin(2.1 * i + seed); zs = .5 + .02 * math.sin(1.7 * i); x = scene(lake, bx, zs, roll, cfg, g) * flaw[..., None]
        y = x[:6].clone(); y[1:] += .1 * 1j * x[:5]; y[:5] += .1 * 1j * x[1:6]; x = torch.cat([y, x[6:]]); a_, b_ = int(28 / c * FS), int(32 / c * FS); sig = math.sqrt(x[0, 3, a_:b_].abs().pow(2).quantile(.3).item() / .357 * 10 ** (-cfg['snr'] / 10)); nz = torch.randn(8, 11, NR, dtype=C, generator=g)
        re = roll + math.radians(.1) * torch.randn(1, generator=g, dtype=D).item(); ze = zs + cfg['zerr'] * torch.randn(1, generator=g, dtype=D).item(); T = truth(lake, bx, zs)
        for k, s in methods(x, nz, sig, re, ze).items(): res.append((cn, k, (Z[s.argmax(1)] - T).float(), (track(s) - T).float()))
    return res
def stats(e): e = e.abs() * 100; q = lambda p: round(torch.quantile(e, p).item()); return dict(typical_cm=q(.5), worst10_cm=q(.9), misses_pct=round((e > 50).float().mean().item() * 100, 1))
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); nl = int(sys.argv[2]); s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 600; R = {}; t0 = time.time()
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for out in p.imap_unordered(job, [(cn, s, 6) for s in range(s0, s0 + nl) for cn in CASES]):
            for cn, k, a, b in out: R.setdefault((cn, k), []).append((a.clone(), b.clone()))
    O = {}
    for cn in CASES:
        print('==', cn, round(time.time() - t0), 's'); far = (RC > 15)
        for k in [q[1] for q in R if q[0] == cn]: a, b = (torch.stack(v) for v in zip(*R[cn, k])); O[cn + ' | ' + k] = dict(raw=stats(a), tracked=stats(b), tracked_far=stats(b[:, far])); r = O[cn + ' | ' + k]; print(f'  {k:44s}', *[f"{n} {v['typical_cm']:4d}/{v['worst10_cm']:4d} cm {v['misses_pct']:5.1f}% missed |" for n, v in r.items()])
    json.dump(O, open('results/results_mad.json', 'w'), indent=1); print('DONE')
