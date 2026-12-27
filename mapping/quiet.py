"""The quiet-zone idea from ../arrays/FLASH.md, checked on a rough solid boulder instead of one to four bright points. Find the boulder with a weak first ping, then fire two senders whose sound cancels there.
Also tried: chasing whatever is brightest from ping to ping, and firing four senders one at a time so software can make any quiet zone afterward (sound adds, so the two are the same physics).
Every method gets 12 pings of the same energy. At 40 m every method gets 15 dB more sound, or nothing could be heard there. Fish sits 12 to 60 cm from the boulder, any side the sonar can see. The whole boat, boulder and fish hold still: motion is not tested here.
Settings are chosen on practice scenes and scored on others. False alarms are fixed at 5% of scenes. Usage: python quiet.py <processes> <practice> <test> <pictures file>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mud, hdr as H
from hdr import D, C, c, pi, TA, FH, NH, FR, NRAW, NF, DF, TP, BW, lit
F3 = [390e3, 450e3, 510e3]; SP = {f: H.chirp(f) for f in F3}; RX = {'our plan, 6 receivers over 40 mm': [0, 6.75, 13, 21.5, 31, 40.5], 'tall unit, 12 receivers over 160 mm': None}; TXO = [-40., -13.3, 13.3, 40.]
def tall():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'arrays')); import aperture; z = aperture.geometry(12, 160); sys.path.pop(0); z = sorted(float(v) * 1e3 for v in z); return [v - z[0] for v in z]
bar = lambda mm: torch.tensor([(-s / 1e3 * math.sin(TA), .5 + s / 1e3 * math.cos(TA)) for s in mm], dtype=D)
def world(seed, YB):
    g = torch.Generator().manual_seed(seed); u = lambda a, b: a + (b - a) * torch.rand(1, generator=g, dtype=D).item(); rn = lambda n: torch.rand(n, generator=g, dtype=D); nz = lambda n: torch.randn(n, generator=g, dtype=D)
    a = u(.25, .5); B = torch.tensor([0., YB, 4. - .3 * a], dtype=D); W_, LY, n = .07 * YB, 8., 22000; P = torch.stack([(rn(n) - .5) * W_, YB - 5 + LY * rn(n), 4 + .012 * nz(n)], 1); k = (P - B).pow(2).sum(1) > a * a; m = (P[k], (nz(n) * math.sqrt(10 ** -3.8 * W_ * LY / n))[k], 1)
    v = nz(12000).reshape(-1, 3); v = v / v.norm(dim=1, keepdim=True); Q = B + a * v * (1 + .02 * nz(4000))[:, None]; cs = (-(v * (Q / Q.norm(dim=1, keepdim=True)))).sum(1).clamp(min=0); k = (Q[:, 2] < 4) & (cs > 0); w = cs[k] * nz(int(k.sum())); r = (Q[k], w * math.sqrt(10 ** ((20 * math.log10(a / 2) - 4) / 10) / w.pow(2).sum()), 0)
    for _ in range(500):
        d, th = u(.12, .6), u(-pi, pi); F = torch.tensor([0., YB + (a + d) * math.cos(th), B[2].item() + (a + d) * math.sin(th)], dtype=D)
        if F[2] < 3.85 and lit(F[None], a, B).item(): break
    L = u(.2, .45); ang, yaw = u(-.3, .3), u(-.8, .8); s = rn(48) - .5; s[:10] = s[:10] * .25; body = torch.stack([s * math.cos(yaw), s * math.sin(yaw), s * math.sin(ang)], 1) * L + nz(144).reshape(-1, 3) * L * .04; w = nz(48); w[:10] *= 2.2; return m, r, (F + body, w * math.sqrt(10 ** ((20 * math.log10(L * 100) - 64) / 10) / w.pow(2).sum()), 1), a, B, F, d, math.atan2(math.sin(th), -math.cos(th))
def field(parts, a, B, tx, rx, T0):  # [sender, receiver, band, frequency], after pulse compression's input
    h = torch.zeros(len(tx), len(rx), len(F3), NH, dtype=D); z3 = lambda q: torch.cat([torch.zeros(len(q), 1, dtype=D), q], 1); t3, r3 = z3(tx), z3(rx)
    for P, A, shade in parts:
        if shade: A = A * lit(P, a, B)
        Pm = P * torch.tensor([1., 1., -1.], dtype=D); hr = P[:, 1]; az = torch.sin(torch.atan2(P[:, 0], hr)); G = [[None, None], [None, None]]
        def leg(e, up, el): q = Pm if up else P; L = (q - e).norm(dim=1); E = torch.atan2(q[:, 2] - e[2], hr); return L, [torch.sinc(el * f / c * torch.sin(E - TA)) * mud.visor(-E, .02 * f / 450e3) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * L / 20) / L * (-.98) ** up for f in F3]
        Lt = [[leg(e, u, 1.6e-3) for u in (0, 1)] for e in t3]; Lr = [[leg(e, u, 1.4e-3) for u in (0, 1)] for e in r3]; bm = [A * torch.sinc(.15 * f / c * az) ** 2 for f in F3]
        for i in range(len(tx)):
            for tu in (0, 1):
                for m in range(len(rx)):
                    for ru in (0, 1):
                        k = (((Lt[i][tu][0] + Lr[m][ru][0]) / c - T0) * FH).round().long(); ok = (k >= 0) & (k < NH); k = k[ok]
                        for j in range(len(F3)): h[i, m, j] += torch.bincount(k, (bm[j] * Lt[i][tu][1][j] * Lr[m][ru][1][j])[ok], NH)
    out = torch.zeros(len(tx), len(rx), len(F3), 2 * HB, dtype=C)
    for j, f in enumerate(F3): k0 = int(round(f / DF)); out[:, :, j] = torch.fft.rfft(h[:, :, j])[..., k0 - HB:k0 + HB] * (SP[f].abs() ** 2)[k0 - HB:k0 + HB] * WIN
    return out
HB = int(45e3 / DF); WIN = torch.hann_window(2 * HB, dtype=D); K0 = [int(round(f / DF)) for f in F3]; OFF = torch.arange(-4, 5, dtype=D) * 12e-6; CAL = {}
def noise(shape, g, n):  # same spectrum the recorder noise has after pulse compression
    s = CAL['sig'] * CAL.get('louder', 1.) / math.sqrt(n) * math.sqrt(NRAW / 2); return torch.stack([(torch.randn(*shape, 2 * HB, dtype=C, generator=g)) * s * math.sqrt(2) * SP[f].abs()[K0[j] - HB:K0[j] + HB] * WIN for j, f in enumerate(F3)], -2)
def base(X): Z = torch.zeros(*X.shape[:-1], NF, dtype=C); Z[..., :HB] = X[..., HB:]; Z[..., -HB:] = X[..., :HB]; return torch.fft.ifft(Z)
def calibrate():
    if not CAL: H.calibrate(); CAL['sig'] = H.CAL['sig']; g = torch.Generator().manual_seed(1); CAL['nf'] = [v.item() for v in base(noise((64,), g, 1)).abs().pow(2).mean((0, 2))]
def gather(y, j, pts, rx, o, T0):  # y [receiver, time] lined up on every point; o = sender spot
    tau = ((pts - o).norm(dim=1)[:, None] + (pts[:, None] - rx[None]).norm(dim=2)) / c; i = ((tau[..., None] - T0 + OFF) * NF * DF).round().long().clamp(0, NF - 1); return y[torch.arange(len(rx))[None, :, None], i] * torch.exp(2j * pi * K0[j] * DF * (tau - T0))[..., None]
def power(v, how):
    if how == 'plain': return v.mean(1).abs().pow(2).mean(-1)
    M = v.shape[1]; R = v @ v.mH / v.shape[-1]; tr = R.diagonal(dim1=1, dim2=2).real.mean(1); return 1 / torch.linalg.inv(R + (.08 * tr + 1e-30)[:, None, None] * torch.eye(M, dtype=D)).sum((1, 2)).real.clamp(min=1e-30)
HOWS = ('plain', 'adaptive')
class Burst:  # adds up pings; every ping is a known mix of the four senders
    def __init__(s, X, tx, rx, T0, pts, seed, hows=HOWS): s.X, s.tx, s.rx, s.T0, s.pts, s.hows = X, tx, rx, T0, pts, hows; s.g = torch.Generator().manual_seed(seed); s.o = tx[1:3].mean(0); s.num = {h: 0. for h in hows}; s.den = 0.; s.maps = []
    def lag(s, p): return ((p[:, None] - s.tx[None]).norm(dim=2) - (p - s.o).norm(dim=1)[:, None]) / c   # extra delay from each sender
    def fire(s, w, n):  # w(band) -> complex drive per sender, unit energy
        W = torch.stack([w(f) for f in F3], 1); return torch.einsum('tj,tmjk->mjk', W, s.X) + noise((len(s.rx),), s.g, n), W
    def add(s, Y, W, n, keep=False):
        y = base(Y); lg = s.lag(s.pts)
        for j, f in enumerate(F3):
            a = (W[:, j][None] * torch.exp(-2j * pi * f * lg)).sum(1).abs() ** 2; v = gather(y[:, j], j, s.pts, s.rx, s.o, s.T0); s.den = s.den + n * a
            for h in s.hows: s.num[h] = s.num[h] + n * power(v, h) / CAL['nf'][j] * 12
    def picture(s): return {h: s.num[h] / (s.den + .15 * s.den.mean()) for h in s.hows}
def steer(tx, o, q, kind):  # drive for the outer pair: 'quiet' cancels at point q
    d = [((q - tx[i]).norm() - (q - o).norm()) / c for i in (0, 3)]
    def w(f): v = torch.zeros(4, dtype=C); v[0] = .5 ** .5 * torch.exp(2j * pi * f * d[0]); v[3] = (-1 if kind == 'quiet' else 1) * .5 ** .5 * torch.exp(2j * pi * f * d[1]); return v
    return w
solo = lambda i: (lambda f: torch.eye(4, dtype=C)[i]); SWING = [.15, .3, .6, 1.2]
def bright(Y, W, B_, grid):  # where is the loudest thing?
    b = Burst(B_.X, B_.tx, B_.rx, B_.T0, grid, 0, ('plain',)); b.add(Y, W, 1); return grid[b.picture()['plain'].argmax()]
def turn(q, o, deg): d = q - o; a = math.radians(deg); return o + torch.stack([d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a)])
def bursts(X, tx, rx, T0, pts, grid, seed, boulder):
    out = {}; mk = lambda k: Burst(X, tx, rx, T0, pts, seed * 100 + k)
    b = mk(0); Y, W = b.fire(solo(1), 12); b.add(Y, W, 12); out['12 identical pings'] = b.picture()
    def quiet(k, list_):
        b = mk(k); Y, W = b.fire(solo(1), 1); b.add(Y, W, 1); q = bright(Y, W, b, grid)
        for deg in list_: n = 11 / len(list_); Y, W = b.fire(steer(tx, b.o, turn(q, b.o, deg), 'quiet'), n); b.add(Y, W, n)
        return b.picture()
    out['quiet zone, held still'] = quiet(1, [0.])
    for i, s in enumerate(SWING): out[f'quiet zone, shifted {s} deg each way'] = quiet(2 + i, [-s, s])
    b = mk(7); Y, W = b.fire(solo(1), 1); b.add(Y, W, 1); q = bright(Y, W, b, grid); g2 = Burst(X, tx, rx, T0, grid, 0, ('plain',)); g2.add(Y, W, 1)
    for _ in range(11): Y, W = b.fire(steer(tx, b.o, q, 'quiet'), 1); b.add(Y, W, 1); g2.add(Y, W, 1); q = grid[(g2.num['plain'] - 0 if False else g2.picture()['plain']).argmax()] if _ % 2 else turn(q, b.o, .3 if _ % 4 == 0 else -.3)
    out['quiet zone, chases the brightest spot'] = b.picture()
    b = mk(8); n = 12; Y, W = b.fire(steer(tx, b.o, boulder, 'quiet'), n); b.add(Y, W, n); out['cheat: told exactly where the boulder is'] = b.picture()
    g = torch.Generator().manual_seed(seed * 100 + 9); y = base(X + noise((4, len(rx)), g, 3)); lg = ((pts[:, None] - tx[None]).norm(dim=2)); num = {h: 0. for h in HOWS}
    for j in range(len(F3)):
        v = torch.cat([gather(y[i, :, j], j, pts, rx, tx[i], T0) for i in range(4)], 1)
        for h in HOWS: num[h] = num[h] + power(v, h) / CAL['nf'][j] * 12
    out['4 senders one at a time, quiet zone in software'] = num; return out
def job(a_):
    seed, rig, YB, keep = a_; calibrate(); CAL['louder'] = 10 ** (-15 / 20) if YB == 40 else 1.; rmm = RX[rig] or tall(); m_, r_, f_, a, B, F, d, side = world(seed, YB); rx, mid = bar(rmm), rmm[-1] / 2; tx = bar([mid + s for s in TXO]); T0 = max(0., 2 * (YB - 5.2) / c); g = torch.Generator().manual_seed(seed + 7); u = torch.rand(len(rx) + 4, 3, 2, generator=g, dtype=D) * 2 - 1; fl = 10 ** (u[..., 0] / 20) * torch.exp(1j * math.radians(5) * u[..., 1]); X0 = field([m_, r_], a, B, tx, rx, T0); X1 = X0 + field([f_], a, B, tx, rx, T0); X0, X1 = (x * fl[None, :len(rx), :, None] * fl[len(rx):][:, None, :, None] for x in (X0, X1))
    full = torch.stack(torch.meshgrid(H.YG + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); dist = (p3 - B).norm(dim=1) - a; roi = (dist > .1) & (dist < .75) & (full[:, 1] < 3.88) & lit(p3, a, B); pts = full if keep else full[roi]; sel = roi if keep else torch.ones(len(pts), dtype=torch.bool); near = sel & ((pts - F[1:]).norm(dim=1) < .13); top = B[1:] + a * torch.tensor([-math.cos(.1), -math.sin(.1)], dtype=D)
    P0, P1 = (bursts(X, tx, rx, T0, pts, full[::2], seed * 10 + q, top) for q, X in ((1, X0), (2, X1))); res = [(rig, YB, n, h, seed, P0[n][h][sel].max().item(), P1[n][h][near].max().item() if near.any() else 0., d, side) for n in P0 for h in HOWS]
    return res, (seed, rig, YB, {n: {h: v.float() for h, v in q.items()} for n, q in P1.items()}, a, B.tolist(), F.tolist()) if keep else None
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); R = {}; keep = []
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for res, pic in p.imap_unordered(job, [(s, r, YB, nt + 500 <= s < nt + 503) for s in range(500, 500 + nt + N) for r in RX for YB in (10., 20., 40.)]):
            for rig, YB, n, h, seed, f0, f1, d, side in res: R.setdefault((rig, YB), {}).setdefault((n, h), []).append((seed, f0, f1, d, side))
            if pic: keep.append(pic)
    cut = lambda q: sorted(v[1] for v in q)[int(.95 * len(q))]; hit = lambda q, t: round(100 * sum(v[2] > t for v in q) / max(1, len(q))); O = {}; best = {}
    for (rig, YB), V in sorted(R.items()):
        print(f'== {rig}, {YB:.0f} m, {time.time() - t0:.0f} s')
        for n in dict.fromkeys(k[0] for k in V):
            tu = {h: [q for q in V[n, h] if q[0] < 500 + nt] for h in HOWS}; h = max(HOWS, key=lambda h: hit(tu[h], cut(tu[h]))); q = [v for v in V[n, h] if v[0] >= 500 + nt]; t = cut(q); r = O[f'{rig} | {YB:.0f} m | {n}'] = dict(found=hit(q, t), practice_threshold_found=hit(q, cut(tu[h])), practice_threshold_false=round(100 * sum(v[1] > cut(tu[h]) for v in q) / len(q)), within_30cm=hit([v for v in q if v[3] < .3], t), farther=hit([v for v in q if v[3] >= .3], t), beams=h, practice=hit(tu[h], cut(tu[h]))); best[rig, YB, n] = h
            print(f"  {n:48s} found {r['found']:3d}% | within 30 cm {r['within_30cm']:3d}% | farther {r['farther']:3d}% | blind threshold: {r['practice_threshold_found']:3d}% found, {r['practice_threshold_false']:2d}% false | {h}")
    json.dump(O, open('results/results_quiet.json', 'w'), indent=1); torch.save(dict(keep=keep, best=best, Y=H.YG, Z=H.ZG), sys.argv[4]); print('DONE')
