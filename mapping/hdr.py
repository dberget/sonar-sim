"""Acoustic HDR: a burst of 12 flashes at different loudness, pitch and angle, merged to find a fish beside a boulder 10 m out in 4 m of water.
Works on raw recorder samples: overlapping 1 ms chirps, lake noise, clipping, limited bits. Then pulse compression, beams, and a merge that ignores clipped flashes, like a phone does.
Every method gets 12 flashes of the same energy. "Loudness" is done with recorder gain, so quiet flashes waste no sound. False alarm rate fixed at 5% of scenes.
Not included: boat motion during the burst (half a second), fish swimming, sound bending, weeds. Usage: python hdr.py <processes> <scenes>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mud
D, C = torch.float64, torch.complex128; c, pi = 1480., math.pi; TA = math.radians(30); FH, NH = 16e6, 2 ** 19; FR, NRAW = 4e6, 2 ** 17; NF = 2 ** 15; DF = FH / NH; TP = 1e-3; BW = 60e3
RIGS = {'our plan (6 receivers)': [0, 6.75, 13, 21.5, 31, 40.5], 'flash rig (8 receivers)': [0, 3.4, 6.75, 13, 21.5, 31, 40.5, 60]}; KH = [270e3, 450e3, 630e3, 810e3]; SPOT = [(0., .5), (0., 1.1), (0., 1.8)]; GAIN = [.4, 2.5, 16.]   # gain 1 puts the boulder exactly at full scale
REC = {'good recorder': (11.5, 125e6), 'cheap recorder': (8.7, 500e3)}; t_ = torch.arange(int(TP * FR), dtype=D) / FR; tap = torch.sin(pi * (torch.arange(len(t_), dtype=D) + .5) / len(t_)) ** .7; fr = torch.arange(NF, dtype=D) * DF
def chirp(f): return torch.fft.rfft(tap * torch.cos(2 * pi * ((f - BW / 2) * t_ + BW / (2 * TP) * t_ ** 2)), NRAW)[:NF]
SP = {f: chirp(f) for f in KH}; el_ = lambda mm: torch.tensor([(-s / 1e3 * math.sin(TA), .5 + s / 1e3 * math.cos(TA)) for s in mm], dtype=D)
def world(seed, YB=10.):
    g = torch.Generator().manual_seed(seed); u = lambda a, b: a + (b - a) * torch.rand(1, generator=g, dtype=D).item(); rn = lambda n: torch.rand(n, generator=g, dtype=D); nz = lambda n: torch.randn(n, generator=g, dtype=D)
    a = u(.25, .5); B = torch.tensor([0., YB, 4. - .3 * a], dtype=D); W_ = .07 * YB; LY = YB + .6; n = int(2400 * LY * W_ / .7); x, y = (rn(n) - .5) * W_, 2.4 + LY * rn(n); P = torch.stack([x, y, 4 + .012 * nz(n)], 1); k = (P - B).pow(2).sum(1) > a * a; mud_ = (P[k], (nz(n) * math.sqrt(10 ** -3.8 * W_ * LY / n))[k])
    v = nz(12000).reshape(-1, 3); v = v / v.norm(dim=1, keepdim=True); Q = B + a * v * (1 + .02 * nz(4000))[:, None]; cs = (-(v * (Q / Q.norm(dim=1, keepdim=True)))).sum(1).clamp(min=0); k = (Q[:, 2] < 4) & (cs > 0); w = cs[k] * nz(int(k.sum())); rock = (Q[k], w * math.sqrt(10 ** ((20 * math.log10(a / 2) - 4) / 10) / w.pow(2).sum()))
    for _ in range(500):  # fish somewhere beside the boulder, in open water the sonar can see
        d, th = u(.12, .6), u(-pi, pi); F = torch.tensor([0., YB + (a + d) * math.cos(th), B[2].item() + (a + d) * math.sin(th)], dtype=D)
        if F[2] < 3.85 and lit(F[None], a, B).item(): break
    L = u(.2, .45); ang, yaw = u(-.3, .3), u(-.8, .8); s = rn(48) - .5; s[:10] = s[:10] * .25; body = torch.stack([s * math.cos(yaw), s * math.sin(yaw), s * math.sin(ang)], 1) * L + nz(144).reshape(-1, 3) * L * .04; w = nz(48); w[:10] *= 2.2; fish_ = (F + body, w * math.sqrt(10 ** ((20 * math.log10(L * 100) - 64) / 10) / w.pow(2).sum())); return mud_, rock, fish_, a, B, F, d
def lit(p, a, B, o=(0., 0., .5)): o = torch.tensor(o, dtype=D); d = p - o; t = ((B - o) * d).sum(1) / d.pow(2).sum(1); return ((o + d * t.clamp(0, .999)[:, None] - B).pow(2).sum(1) > a * a)
def field(parts, a, B, rx, spot, flaw, bands):  # echo spectrum at each receiver and band
    tx = torch.tensor([0., *spot], dtype=D); H = torch.zeros(len(rx), len(bands), NF, dtype=C); R3 = torch.cat([torch.zeros(len(rx), 1, dtype=D), rx], 1)
    for P, A, shade in parts:
        if shade: A = A * lit(P, a, B, tx.tolist()) * lit(P, a, B)
        Pm = P * torch.tensor([1., 1., -1.], dtype=D); hr = P[:, 1]
        for tu in (0, 1):
            q = Pm if tu else P; L1 = (q - tx).norm(dim=1); Et = torch.atan2(q[:, 2] - tx[2], hr)
            for ru in (0, 1):
                q = Pm if ru else P; w = (-.98) ** (tu + ru)
                for m in range(len(rx)):
                    L2 = (q - R3[m]).norm(dim=1); Er = torch.atan2(q[:, 2] - R3[m, 2], hr); i = ((L1 + L2) / c * FH).round().long().clamp(0, NH - 1)
                    for j, f in enumerate(bands): lam = c / f; s = A * w * (torch.sinc(.15 / lam * torch.sin(torch.atan2(P[:, 0], hr))) ** 2 * torch.sinc(1.6e-3 / lam * torch.sin(Et - TA)) * torch.sinc(1.4e-3 / lam * torch.sin(Er - TA))) * mud.visor(-Et, .02 * f / 450e3) * mud.visor(-Er, .02 * f / 450e3) / (L1 * L2) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * (L1 + L2) / 20); H[m, j] += torch.fft.rfft(torch.bincount(i, s, NH))[:NF]
    return H * flaw[:, :len(bands), None] if flaw is not None else H
def raw(H, f): X = torch.zeros(*H.shape[:-1], NRAW // 2 + 1, dtype=C); X[..., :NF] = H * SP[f]; return torch.fft.irfft(X, NRAW)
def squeeze(x, f):  # pulse compression, down to a 1 MHz complex baseband
    X = torch.fft.rfft(x)[..., :NF] * SP[f].conj(); k0 = int(round(f / DF)); h = int(45e3 / DF); Z = torch.zeros(*x.shape[:-1], NF, dtype=C); sl = X[..., k0 - h:k0 + h]; sl = sl * torch.hann_window(2 * h, dtype=D); Z[..., :h] = sl[..., h:]; Z[..., -h:] = sl[..., :h]; return torch.fft.ifft(Z), k0 * DF
YG, ZG = torch.arange(-1.2, 1.21, .04, dtype=D), torch.arange(2.2, 4.01, .04, dtype=D); grid = lambda YB: torch.stack(torch.meshgrid(YG + YB, ZG, indexing='ij'), -1).reshape(-1, 2); OFF = torch.arange(-4, 5, dtype=D) * 12e-6
def look(y, fb, rx, spot, PTS): tau = ((PTS - torch.tensor(spot, dtype=D)).norm(dim=1)[:, None] + (PTS[:, None] - rx[None]).norm(dim=2)) / c; i = ((tau[..., None] + OFF) * NF * DF).round().long().clamp(0, NF - 1); return y[torch.arange(len(rx))[None, :, None], i] * torch.exp(2j * pi * fb * tau)[..., None], tau
def picture(v, how): 
    M = v.shape[1]
    if how == 'plain': return v.mean(1).abs().pow(2).mean(-1)
    R = v @ v.mH / v.shape[-1]; tr = R.diagonal(dim1=1, dim2=2).real.mean(1); return 1 / torch.linalg.inv(R + (.08 * tr + 1e-30)[:, None, None] * torch.eye(M, dtype=D)).sum((1, 2)).real.clamp(min=1e-30)
F0 = [450e3]; PLANS = {'1 flash': lambda g: [(f, g, 0, 1) for f in F0], '12 identical flashes': lambda g: [(f, g, 0, 12) for f in F0], 'loudness only': lambda g: [(450e3, k, 0, 4) for k in range(3)], 'pitch only': lambda g: [(f, g, 0, 3) for f in KH], 'angle only': lambda g: [(450e3, g, s, 4) for s in range(3)], 'pitch + angle': lambda g: [(f, g, s, 1) for f in KH for s in range(3)], 'full HDR: loudness + pitch + angle': lambda g: [(f, (i + s) % 3, s, 1) for i, f in enumerate(KH) for s in range(3)]}
CAL = {}
def shoot(Hs, fl, rec, rx, key, seed, PTS, YB):
    sig, peak = CAL['sig'], CAL['peak'][YB]; bits, fs = REC[rec]; groups = {}; g = torch.Generator().manual_seed(seed)
    for f, k, s, n in fl:
        x = raw(Hs[s][:, KH.index(f)], f); G = GAIN[k] / peak; q2 = (2 / 2 ** bits) ** 2 / 12 * (FR / fs); r = (x + torch.randn(x.shape, dtype=D, generator=g) * sig / math.sqrt(n)) * G; clip = r.abs() > 1; r = r.clamp(-1, 1) + torch.randn(x.shape, dtype=D, generator=g) * math.sqrt(q2 / n); y, fb = squeeze(r / G, f); v, tau = look(y, fb, rx, SPOT[s], PTS); cs = torch.cat([torch.zeros(1, dtype=D), clip.double().sum(0).cumsum(0)]); a = (tau[:, 0] * FR).long().clamp(0, NRAW - 1); b = (a + int(TP * FR)).clamp(max=NRAW); bad = (cs[b] - cs[a]) / (TP * FR * len(rx)); nv = (sig ** 2 + q2 / G ** 2) / n; groups.setdefault((f, s), []).append((v, (bad < .003).double() / nv + 1e-9 / nv / GAIN[k] ** 2, bad < .003, fb))
    out = {}
    for how in ('plain', 'adaptive'):
        I, K = [], []
        for (f, s), q in groups.items(): W = sum(w for _, w, _, _ in q); v = sum(v * w[:, None, None] for v, w, _, _ in q) / W[:, None, None]; K.append(torch.stack([o for _, _, o, _ in q]).any(0).double() + .02); I.append(torch.log(picture(v, how) / CAL['nf'][f] + 1e-3))
        I, K = torch.stack(I), torch.stack(K); out[how + ', average'] = (I * K).sum(0) / K.sum(0)
        if len(I) > 2: J = (I + 1e3 * (K < .5)).sort(0).values; out[how + ', steadiest'] = J[:max(1, len(I) // 3)].mean(0).clamp(max=99)
    return out
def calibrate():
    if CAL: return
    rx = el_([0]); mud_, rock, _, a, B, _, _ = world(99, 12.); H = field([(*mud_, 0)], a, B, rx, SPOT[0], None, KH); y, fb = squeeze(raw(H[:, 1], 450e3), 450e3); i0, i1 = (int(2 * r / c * NF * DF) for r in (13.8, 14.6)); lev = y[0, i0:i1].abs().pow(2).mean().item(); u = torch.randn(1, NRAW, dtype=D, generator=torch.Generator().manual_seed(1)); CAL['nf'] = {}
    for f in KH: CAL['nf'][f] = squeeze(u, f)[0].abs().pow(2).mean().item()
    CAL['sig'] = math.sqrt(lev / 10 ** .4 / CAL['nf'][450e3]); CAL['nf'] = {f: v * CAL['sig'] ** 2 / 12 for f, v in CAL['nf'].items()}; CAL['peak'] = {}
    for YB in (10., 20.):
        pk = []
        for s in range(90, 95): m, r, _, a, B, _, _ = world(s, YB); pk.append(raw(field([(*r, 0)], a, B, rx, SPOT[0], None, KH)[:, 1], 450e3).abs().max().item())
        CAL['peak'][YB] = sorted(pk)[2]
def moving(Hb, parts, a, B, rx, flaw, seed, PTS, speed, with_fish):  # 12 flashes; line each one up on the still background, subtract it, see what is left
    g = torch.Generator().manual_seed(seed); Y_ = []; f = 450e3; S = torch.tensor([math.hypot(*(rx[m] - rx[0]).tolist()) for m in range(len(rx))], dtype=D)
    for k in range(12):
        H = Hb[:, 1]
        if with_fish: H = H + field([(parts[0] + torch.tensor([0., speed * .04 * k, .4 * speed * .04 * k], dtype=D), parts[1], 1)], a, B, rx, SPOT[0], flaw, KH[1:2] if False else KH)[:, 1]
        j1, j2 = (torch.randn(2, generator=g, dtype=D) * torch.tensor([3e-4, math.radians(.02)], dtype=D)).tolist(); H = H * torch.exp(-2j * pi * (2 * j1 - S * j2)[:, None] / c * fr); x = raw(H, f) + torch.randn(len(rx), NRAW, dtype=D, generator=g) * CAL['sig']; y, fb = squeeze(x, f); Y_.append(y)
    Y_ = torch.stack(Y_); ref = Y_.mean(0)
    for _ in range(3): w = 1 / (ref.abs() ** 2 + ref.abs().pow(2).mean() * 1e-3); gk = (Y_ * ref.conj() * w).sum(-1) / (ref.abs() ** 2 * w).sum(-1); ref = (Y_ / gk[..., None]).mean(0)
    Z_ = Y_ / gk[..., None] - ref; return {how + ', average': torch.log(sum(picture(look(z, fb, rx, SPOT[0], PTS)[0], how) for z in Z_) / 12 / CAL['nf'][f] + 1e-3) for how in ('plain', 'adaptive')}
def job(a_):
    seed, rig, YB, keep = a_; calibrate(); PTS = grid(YB); m_, r_, f_, a, B, F, d = world(seed, YB); rx = el_(RIGS[rig]); gg = torch.Generator().manual_seed(seed + 7); u = torch.rand(len(rx), 4, 2, generator=gg, dtype=D) * 2 - 1; flaw = 10 ** (u[..., 0] / 20) * torch.exp(1j * math.radians(5) * u[..., 1]); p3 = torch.cat([torch.zeros(len(PTS), 1, dtype=D), PTS], 1); dist = (p3 - B).norm(dim=1) - a; roi = (dist > .1) & (dist < .75) & (PTS[:, 1] < 3.88) & lit(p3, a, B); near = roi & ((p3 - F).norm(dim=1) < .13)
    H0 = [field([(*m_, 1), (*r_, 0)], a, B, rx, s, flaw, KH) for s in SPOT]; H1 = [h + field([(*f_, 1)], a, B, rx, s, flaw, KH) for h, s in zip(H0, SPOT)]; res = []; pics = {}
    def add(rec, n, g, P0, P1):
        for how in P0: res.append((rig, YB, rec, n, g, how, seed, P0[how][roi].max().item(), P1[how][near].max().item() if near.any() else -99., d))
        if keep: pics[rec, n, g] = {h: v.float().clone() for h, v in P1.items()}
    for rec in REC:
        for n, mk in PLANS.items():
            if rec[0] == 'c' and n not in ('12 identical flashes', 'loudness only', 'full HDR: loudness + pitch + angle'): continue
            for g in ([0] if n.startswith(('loud', 'full')) else [0, 1, 2]): add(rec, n, g, *(shoot(H, mk(g), rec, rx, n, seed * 10 + q, PTS, YB) for q, H in ((1, H0), (2, H1))))
    for sp in (.01, .05): add('good recorder', f'motion: fish drifting {sp * 100:.0f} cm a second', 0, *(moving(H0[0], f_, a, B, rx, flaw, seed * 10 + 3 + q, PTS, sp, q) for q in (0, 1)))
    return res, (seed, rig, YB, pics, a, B.tolist(), F.tolist()) if keep else None
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); T = {}; keep = []
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for res, pic in p.imap_unordered(job, [(s, r, YB, 300 + nt <= s < 306 + nt) for s in range(300, 300 + nt + N) for r in RIGS for YB in (10., 20.)]):
            for rig, YB, rec, n, g, how, seed, f0, f1, d in res: T.setdefault((rig, YB, rec, n), {}).setdefault((g, how), []).append((seed, f0, f1, d))
            if pic: keep.append(pic)
    O = {}; BEST = {}; cut = lambda q: sorted(v[1] for v in q)[int(.95 * len(q))]; hits = lambda q, th: sum(v[2] > th for v in q) / max(1, len(q))
    for key, V in T.items():
        tune = {k: [q for q in v if q[0] < 300 + nt] for k, v in V.items()}; test = {k: [q for q in v if q[0] >= 300 + nt] for k, v in V.items()}; k = max(tune, key=lambda k: hits(tune[k], cut(tune[k]))); q = test[k]; th = cut(q); O[' | '.join(map(str, key))] = dict(found=round(hits(q, th) * 100), within_30cm=round(hits([v for v in q if v[3] < .3], th) * 100), farther=round(hits([v for v in q if v[3] >= .3], th) * 100), gain=k[0], merge=k[1]); BEST[key] = k
    for YB in (10., 20.):
        for rig in RIGS:
            print(f'== {YB:.0f} m, {rig}, {time.time() - t0:.0f} s')
            for key in T:
                if key[:2] == (rig, YB): r = O[' | '.join(map(str, key))]; print(f"  {key[2][:5]:5s} {key[3]:38s} found {r['found']:3d}% | within 30 cm {r['within_30cm']:3d}% | farther {r['farther']:3d}%   (gain {r['gain']}, {r['merge']})")
    json.dump(O, open('results/results_hdr.json', 'w'), indent=1); torch.save(dict(keep=keep, best=BEST, Y=YG, Z=ZG), sys.argv[4]); print('DONE')
