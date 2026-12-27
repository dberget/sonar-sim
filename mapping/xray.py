"""Brush X-ray: can a LiveScope-size strip pick out a bass hiding in a brush pile by its small movements? One 146 mm strip of 156 pieces, normal 45 degrees down, each viewing angle heard at its own pitch (560 to 1,040 kHz), as we think the LVS34 does.
Pile of 25 to 60 sticks, 30 to 43 ft out, mud bottom at 13 ft. Bass 12 to 24 inches in the pile: 'hovering' (drifts 3 mm/s, gentle tail) or 'cruising' (3 cm/s, full tail beat). Boat drifts 1 or 5 cm/s. Optional 30 weed stems in and around the pile, tips swaying 15 mm.
Two seconds at 15 pings a second. The still scene is fitted and removed in one-second windows. Software knows the boat's path to .04 mm, the error the mud echo gave us for another receiver. Not modeled: sticks hiding the fish, current moving the sticks, real loudness.
Usage: python xray.py <scenes>"""
import json, math, os, sys, time
import torch, dip
dip.NP, dip.DT = 32, 1 / 15
import drift; drift.NP, drift.DT = 32, 1 / 15
import garmin as M, fish3d, votes_data as Vd
from hdr import D, pi
NP, DT, dev, CC, rad, c = 32, 1 / 15, M.dev, torch.complex64, M.rad, M.c; BANDS = [560e3 + 80e3 * i for i in range(7)]; N = 156; PITCH = .146 / N
def strip(): u = (torch.arange(N, dtype=D) - (N - 1) / 2) * PITCH; o = torch.zeros(N, dtype=D); return dict(pos=torch.stack([o, u, o], 1), ew=M.V(1, 0, 0).expand(N, 3), eh=M.V(0, 1, 0).expand(N, 3), w=o + .0047, h=o + PITCH, tx=(.0047, PITCH), aim=rad(45), f=[M.K(b) for b in BANDS], az=[0.], el=[0.], watts=500., visor=False)
U = strip(); src = open(fish3d.__file__).read(); a_ = "ph = u(0, 2 * pi); amp = u(.02, .09) * L"; assert src.count(a_) == 1; Fi = type(sys)('fish_alive'); Fi.__file__ = fish3d.__file__; exec(compile(src.replace(a_, "ph = u(0, 2 * pi) + PHASE; amp = u(.02, .09) * L * GAIN"), 'fish_alive', 'exec'), Fi.__dict__)   # the same fish, with a tail that beats
def bass(F, L, yaw, seed, how, di):  # one fish per ping -> [ping, points, 3], [ping, points]
    sp, hz, gain = ((.003, 1., .35) if how == 'hovering' else (.03, 2.2, 1.)); Ps = []
    for k in range(NP): Fi.PHASE, Fi.GAIN = 2 * pi * hz * k * DT, gain; p, w = Fi.make(L, yaw, 0., seed, n=6000, view=(-F[0].item(), -F[1].item(), M.OZ - F[2].item()), kind='bass'); Ps.append((F + p + di * sp * DT * (k - (NP - 1) / 2), w))
    m = max(len(w) for _, w in Ps); X = torch.zeros(NP, m, 3, dtype=D) + F; A = torch.zeros(NP, m, dtype=D)
    for k, (p, w) in enumerate(Ps): X[k, :len(p)] = p; A[k, :len(w)] = w
    return X, A
def scene(seed):
    g = torch.Generator().manual_seed(seed); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); rn = lambda n: torch.rand(n, generator=g, dtype=D); nz = lambda n: torch.randn(n, generator=g, dtype=D); YB = u(9.2, 13.); R0 = math.hypot(YB, 3.); n = 36000; wd = rad(18); a, b = YB - 2.6, YB + 2.4
    rr = (a * a + (b * b - a * a) * rn(n)).sqrt(); th = wd * (2 * rn(n) - 1); mudP = torch.stack([rr * torch.sin(th), rr * torch.cos(th), 4 + .012 * nz(n)], 1); mudA = nz(n) * math.sqrt(10 ** -3.8 * wd * (b * b - a * a) / n)
    sticks = Vd.rods(g, u, YB, int(u(25, 60)), lambda: M.V(u(-.6, .6), YB + u(-.8, .8), 4 - u(.1, 1.3))); brP, brA = torch.cat([q[0] for q in sticks]), torch.cat([q[1] for q in sticks]); wP, wA = [], []
    for _ in range(30):
        k = 90; top = u(.4, 1.5); t = rn(k); x0, y0, ph, hz, dr = u(-.8, .8), YB + u(-1.3, 1.3), u(0, 2 * pi), u(.35, .6), u(0, 2 * pi); P = torch.stack([x0 + .015 * nz(k), y0 + .015 * nz(k), 4 - top * t], 1); sw = .015 * t ** 2; wP.append(torch.stack([P + torch.stack([sw * math.cos(dr), sw * math.sin(dr), 0 * sw], 1) * math.sin(2 * pi * hz * q * DT + ph) for q in range(NP)])); wA.append(nz(k) * math.sqrt(10 ** (u(-60, -45) / 10) / k))
    F = M.V(u(-.35, .35), YB + u(-.6, .6), 4 - u(.25, 1.1)); L = u(.305, .61); yaw = u(-pi, pi); di = torch.randn(3, generator=g, dtype=D); di = di / di.norm(); return dict(seed=seed, YB=YB, mud=(mudP, mudA), brush=(brP, brA), weeds=(torch.cat(wP, 1), torch.cat(wA)), F=F, L=L, yaw=yaw, di=di, g=g)
WINS = [range(0, 16), range(8, 24), range(16, 32)]; B16 = torch.linalg.qr(torch.stack([torch.linspace(-1, 1, 16) ** q for q in (0, 1, 2)], 1))[0].to(CC); ELS = torch.arange(3., 24.6, .25, dtype=D)
def look(Y, pos, t0, R, batch=1500):  # Y [variant, piece, ping, band, time] -> still picture, moving picture: [variant, distance, angle]
    q, e = torch.meshgrid(torch.arange(R - 1.9, R + 1.9, .02, dtype=D), ELS, indexing='ij'); s = q.shape; q, e = q.reshape(-1), e.reshape(-1); p = torch.stack([0 * q, M.OY + q * torch.cos(torch.deg2rad(e)), M.OZ + q * torch.sin(torch.deg2rad(e))], 1).to(dev); want = c / (4 * PITCH * torch.sin(torch.deg2rad((45 - e).clamp(min=20.)))); fs = torch.tensor(U['f'], dtype=D); bd = (want[:, None] - fs[None]).abs().argmin(1).to(dev); nv, n, _, nb, nt = Y.shape; still, move = torch.zeros(nv, len(p), device=dev), torch.zeros(nv, len(p), device=dev); B = B16.to(dev); fr = [M.frame(U['aim'], o) for o in pos]
    for j in range(nb):
        ix = (bd == j).nonzero()[:, 0]
        for c0 in range(0, len(ix), batch):
            ii = ix[c0:c0 + batch]; pp = p[ii]; v = torch.zeros(nv, len(ii), NP, dtype=CC, device=dev)
            for k, (A_, o) in enumerate(fr):
                rx = U['pos'].to(dev) @ A_.to(dev) + o.to(dev); tau = ((pp - o.to(dev)).norm(dim=1) + torch.cdist(rx, pp)) / c - t0; x = tau * M.FS / M.DEC; i = x.floor().long().clamp(1, nt - 3); f = (x - i).float(); C4 = (-f * (f - 1) * (f - 2) / 6, (f + 1) * (f - 1) * (f - 2) / 2, -(f + 1) * f * (f - 2) / 2, (f + 1) * f * (f - 1) / 6); ie = i[None].expand(nv, -1, -1); v[:, :, k] = (sum(w[None] * Y[:, :, k, j].gather(2, ie + m) for m, w in zip((-1, 0, 1, 2), C4)) * torch.polar(torch.ones_like(f), (2 * pi * torch.remainder(U['f'][j] * tau, 1)).float())[None]).mean(1)
            for w in WINS: z = v[:, :, list(w)]; co = torch.einsum('kq,vpk->vpq', B, z); move[:, ii] += ((z - torch.einsum('kq,vpq->vpk', B, co)).abs() ** 2).mean(2) / len(WINS); still[:, ii] += (z.abs() ** 2).mean(2) / len(WINS)
    sm = lambda m: torch.nn.functional.avg_pool2d(m.reshape(nv, 1, *s), (5, 3), 1, (2, 1), count_include_pad=False)[:, 0]; nf = M.NFL * len(U['f']) / 3 * 4 / U['watts']; return sm(still) / nf, sm(move) / nf, q.reshape(s), e.reshape(s)
def xray(st, mv, q): ring = torch.stack([st[:, max(0, i - 4):i + 5].amax((1, 2)) for i in range(st.shape[1])], 1)[:, :, None]; return mv / (1 + .003 * ring)   # movement, judged against how loud the still things at that distance are
def run(seed, keep=False):
    s = scene(seed); R = math.hypot(s['YB'], 3.); t0 = 2 * (R - 2.2) / c; nt = int(4.6 * 2 / c * M.FS) // M.DEC * M.DEC; g = s['g']; out = {}; imgs = {}; fish = {h: bass(s['F'], s['L'], s['yaw'], seed, h, s['di']) for h in ('hovering', 'cruising')}; gd = torch.Generator(dev).manual_seed(seed); Rf = math.hypot(s['F'][1].item() - M.OY, s['F'][2].item() - M.OZ); ef = math.degrees(math.atan2(s['F'][2].item() - M.OZ, s['F'][1].item() - M.OY))
    for boat in ('slow drift, 1 cm/s', 'drift, 5 cm/s'):
        pos = drift.path(drift.BOAT[boat], g); heard = pos + .04e-3 * torch.randn(NP, 4, generator=g, dtype=D) * M.V(1., 1., 1., 0.); ec = lambda q, sc: M.echoes(*q, U, pos, t0, nt, sc); base = ec(s['mud'], False) + ec(s['brush'], True); wd = ec(s['weeds'], False); fx = {h: ec(q, True) for h, q in fish.items()}; er = torch.randn(N, len(BANDS), 2, generator=g).to(dev); er = torch.polar(10 ** (1 * er[..., 0] / 20), rad(6) * er[..., 1])[:, None, :, None]
        for place, b in (('brush', base), ('brush and swaying weeds', base + wd)):
            Y = torch.stack([b, b + fx['hovering'], b + fx['cruising']]) * er; ns = math.sqrt(len(BANDS) / 3 * 4 / U['watts'])
            for v in range(3):
                for c0 in range(0, N, 12): Y[v, c0:c0 + 12] += M.hiss((12, NP, len(BANDS)), nt, gd) * ns
            st, mv, q, e = look(Y, heard, t0, R); xr = xray(st, mv, q); ok = ((q - Rf).abs() < .25) & ((e - ef).abs() < 2.); top = {}
            for nm, im in (('normal', st), ('xray', xr)): i = im.flatten(1).argmax(1).cpu(); near = im[:, ok.to(dev)].amax(1); top[nm] = dict(peak=im.flatten(1).amax(1).tolist(), near=near.tolist(), hit=[bool(ok.reshape(-1)[j]) for j in i])
            out[f'{boat} | {place}'] = top
            if keep: imgs[f'{boat} | {place}'] = dict(still=st.cpu(), xray=xr.cpu(), q=q, e=e)
        del base, wd, fx, Y
    r = dict(seed=seed, YB=s['YB'], L=s['L'], F=s['F'].tolist(), Rf=Rf, ef=ef, out=out); (torch.save(dict(r, imgs=imgs), f'results/xray_{seed}.pt') if keep else None); return r
def report(R_):
    print(f'\nBass hidden in a brush pile, {len(R_)} piles. Found = the brightest spot in the whole view is the bass, and it beats 95% of piles with no fish'); O = {}
    for k in R_[0]['out']:
        for nm in ('normal', 'xray'): cut = sorted(r['out'][k][nm]['peak'][0] for r in R_)[int(.95 * len(R_))]; h = [100 * sum(r['out'][k][nm]['hit'][v] and r['out'][k][nm]['peak'][v] > cut for r in R_) / len(R_) for v in (1, 2)]; b = [100 * sum(r['out'][k][nm]['hit'][v] for r in R_) / len(R_) for v in (1, 2)]; O[f'{k} | {nm}'] = dict(hovering=h[0], cruising=h[1], brightest=b); print(f'{k:46s} {nm:7s} hovering {h[0]:4.0f}%  cruising {h[1]:4.0f}%   (bass is the brightest spot: {b[0]:.0f}%, {b[1]:.0f}%)')
    json.dump(O, open('results/results_xray.json', 'w'), indent=1)
if __name__ == '__main__':
    torch.set_grad_enabled(False); os.makedirs('results', exist_ok=True); log = 'results/xray_rows.jsonl'; R_ = [json.loads(q) for q in open(log)] if os.path.exists(log) else []; had = {r['seed'] for r in R_}; keep = open(log, 'a'); t0 = time.time()
    for s in range(70000, 70000 + int(sys.argv[1])):
        if s in had: continue
        r = run(s, s < 70003); R_.append(r); keep.write(json.dumps(r) + '\n'); keep.flush(); print(len(R_), 'of', sys.argv[1], f'{time.time() - t0:.0f} s', flush=True)
    report(R_); print('DONE')
