"""Garmin's 468 pieces in our own fish test, beside our receivers. Fish 12 inches and up at ANY depth, 10 to 50 ft out, 0, 5 or 9 degrees off to the side, mud bottom at 13 ft, boat drifting 1 cm a second, movement as the clue.
Garmin unit: Codex's assumed X, three lines of 156 over 146 mm, turned +8, 0 and -8 degrees on a face aimed 45 degrees down, 530 to 1,100 kHz as five 60 kHz slices. Every piece has its own place, size and facing.
Best case for it: all 468 are heard separately and focused in software, which the real wiring may not allow. Piece width (4.7 mm, for a 20 degree side view) and the sender (one piece-sized fan) are guesses.
Same rules for all: watts spread over the beam, bigger faces hear with less noise. Software is told the boat's path to .03 mm. Not modeled: how loud mud is at each pitch, so high pitches may be flattered. Usage: python garmin.py <lakes per distance> [start at, to split the work]"""
import json, math, os, sys, time
import torch, mud, quiet as Q, dip as P, fish3d, drift as R, hdr as H
from hdr import D, pi, NF, DF
c = 1480.; NP, DT = P.NP, P.DT; OY, OZ = -.04, .57; FS, DEC = 2e6, 8; CC = torch.complex64; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AZ = (0., 5., 9.); DIST = (3., 5., 8., 11.5, 15.); rad = math.radians; V = lambda *a: torch.tensor(a, dtype=D)
K = lambda f: int(round(f / DF)) * DF
def boxes(E, aim, bands, az, el, watts=4., visor=True):  # E: (across, down the face, width, height) in mm, centers
    n = len(E); e = torch.tensor(E, dtype=D) / 1e3; return dict(pos=torch.stack([e[:, 0], e[:, 1], 0 * e[:, 0]], 1), ew=V(1, 0, 0).expand(n, 3), eh=V(0, 1, 0).expand(n, 3), w=e[:, 2], h=e[:, 3], tx=(.008, .008), aim=rad(aim), f=[K(b) for b in bands], az=az, el=el, watts=watts, visor=visor)
def lvs34(n=156, length=.146, turn=8., watts=500.):
    u = ((torch.arange(n, dtype=D) + .5) / n - .5) * length; pos, ew, eh = [], [], []
    for th, dep in ((turn, -.002), (0., 0.), (-turn, .002)): s, k = math.sin(rad(th)), math.cos(rad(th)); pos.append(torch.stack([u * s, u * k, 0 * u + dep], 1)); eh.append(V(s, k, 0).expand(n, 3)); ew.append(V(k, -s, 0).expand(n, 3))
    m = 3 * n; return dict(pos=torch.cat(pos), ew=torch.cat(ew), eh=torch.cat(eh), w=torch.full((m,), .0047, dtype=D), h=torch.full((m,), length / n, dtype=D), tx=(.0047, length / n), aim=rad(45), f=[K(b) for b in (560e3, 690e3, 815e3, 940e3, 1070e3)], az=[0.], el=torch.arange(-1., 112.6, .4).tolist(), watts=watts, visor=False)
OUR = (390e3, 450e3, 510e3); A1 = torch.arange(-12, 12.1, 1.5).tolist(); E1 = [2., 10., 20., 35., 55.]; keys = lambda xs: [(x, 0., 4., 32.) for x in xs]
UNITS = {'Garmin X, 468 pieces, 500 W': lvs34(), 'ours: 6 tall strips': boxes(keys([-10, -6, -2, 2, 6, 10]), 10, OUR, A1, E1), 'ours: 3 tall strips': boxes([(-6, 0, 4, 32), (0, 0, 8, 32), (6, 0, 4, 32)], 10, OUR, A1, E1), 'ours: 6 squares in a row': boxes([(8.5 * (i - 2.5), 0, 8, 8) for i in range(6)], 10, OUR, A1, E1), 'ours: 6 squares in an L': boxes([(x - 20, y - 20, 8, 8) for x, y in ((0, 40), (8, 40), (24, 40), (40, 40), (0, 24), (0, 0))], 10, OUR, A1, torch.arange(0, 61, 4.).tolist())}
def frame(aim, o): a = aim + o[3]; s, k = torch.sin(a), torch.cos(a); z = torch.zeros((), dtype=D); one = z + 1; return torch.stack([torch.stack([one, z, z]), torch.stack([z, -s, k]), torch.stack([z, k, s])]), V(0, OY, OZ) + torch.stack([o[0], o[1], o[2]])   # rows: across, down the face, outward
def env():
    f = 450e3; k = int(round(f / DF)); x = (Q.SP[f].abs() ** 2)[k - Q.HB:k + Q.HB] * Q.WIN; z = torch.zeros(2 * NF, dtype=torch.complex128); z[:Q.HB] = x[Q.HB:]; z[-Q.HB:] = x[:Q.HB]; z = torch.fft.ifft(z) * 2; return torch.cat([z[-320:], z[:320]])
def echoes(X, A, U, pos, t0, nt, scale=False):  # X [points, 3] or [ping, points, 3], A likewise -> [piece, ping, band, time]
    n, nb = len(U['pos']), len(U['f']); X, A = X.to(dev), A.to(dev).float(); G = torch.fft.fft(env().to(dev), nt + 640).to(CC); out = torch.zeros(n, NP, nb, nt // DEC, dtype=CC, device=dev); fs = torch.tensor(U['f'], dtype=D, device=dev); ab = 10 ** (-.22e-6 * (fs / 1e3) ** 2 / 20)
    def leg(x, p, ew, eh, en, w, h, up, ref):  # x [1 or m, pts, 3], p [m, 1, 3]
        v = x * V(1., 1., -1. if up else 1.).to(dev) - p; L = v.norm(dim=-1); d = v / L[..., None]; sw, sh, cn = ((d * e).sum(-1) for e in (ew, eh, en)); E = torch.asin(d[..., 2].clamp(-1, 1)); g = (w * h / ref).sqrt() * cn.clamp(min=0) * (-.98) ** up / L; return L, lambda f, a: (g * torch.sinc(w * f / c * sw) * torch.sinc(h * f / c * sh) * a ** L * (mud.visor(-E, .02 * f / 450e3) if U['visor'] else 1.)).float()
    for k in range(NP):
        M, o = frame(U['aim'], pos[k]); M, o = M.to(dev), o.to(dev); x = (X if X.dim() == 2 else X[k])[None]; rx = U['pos'].to(dev) @ M + o; ew, eh = U['ew'].to(dev) @ M, U['eh'].to(dev) @ M; en = M[2]; ws, hs = U['w'].to(dev), U['h'].to(dev); tw, th = (torch.tensor(q, dtype=D, device=dev) for q in U['tx'])
        for a in range(0, n, 24):
            b = min(n, a + 24); m = b - a; Z = torch.zeros(m * nt, nb, dtype=CC, device=dev)
            for s in (0, 1):
                Lt, gt = leg(x, o[None, None], M[0], M[1], en, tw, th, s, .135 * 1.6e-3)
                for r in (0, 1):
                    Lr, gr = leg(x, rx[a:b, None], ew[a:b, None], eh[a:b, None], en, ws[a:b, None], hs[a:b, None], r, .045 * 1.4e-3); q = (Lt + Lr) / c - t0; i = (q * FS).floor().long(); ok = (i >= 0) & (i < nt - 1); ti, pi_ = ok.nonzero(as_tuple=True); qa = q[ok]; at = ti * nt + i[ok]; fr = (qa * FS - i[ok]).float()[:, None]
                    W = torch.stack([torch.polar((gt(f, e)[0][pi_] * gr(f, e)[ok] * (A if A.dim() == 1 else A[k])[pi_] * (f / 450e3 if scale else 1.)).float(), (-2 * pi * torch.remainder(f * qa, 1)).float()) for f, e in zip(fs, ab)], 1); Z.index_add_(0, at, W * (1 - fr)); Z.index_add_(0, at + 1, W * fr)
            out[a:b, k] = torch.fft.ifft(torch.fft.fft(Z.reshape(m, nt, nb).transpose(1, 2), nt + 640) * G)[..., 320:320 + nt:DEC]
    return out
BT = torch.linalg.qr(torch.stack([torch.linspace(-1, 1, NP) ** q for q in (0, 1, 2)], 1))[0].to(CC)
def movers(Y, U, pos, t0, YB):  # Y [variant, piece, ping, band, time] -> loudest mover per variant: loudness, distance, angle, depth
    q, a, e = torch.meshgrid(torch.arange(YB - 1.3, YB + 1.31, .02, dtype=D), torch.tensor(U['az'], dtype=D), torch.tensor(U['el'], dtype=D), indexing='ij'); s = q.shape; z = OZ + q * torch.sin(torch.deg2rad(e)); y = q * torch.cos(torch.deg2rad(e)); p = torch.stack([y * torch.sin(torch.deg2rad(a)), OY + y * torch.cos(torch.deg2rad(a)), z], -1).reshape(-1, 3).to(dev); good = ((z < 3.9) & (z > .15)).to(dev); nv, n, _, nb, nt = Y.shape; mv = torch.zeros(nv, len(p), device=dev); st0 = mv.clone(); B = BT.to(dev); nf = NFL * len(U['f']) / 3 * 4 / U['watts']
    P_ = [frame(U['aim'], o) for o in pos]
    for c0 in range(0, len(p), 2500):
        pp = p[c0:c0 + 2500]; v = torch.zeros(nv, len(pp), NP, nb, dtype=CC, device=dev)
        for k, (M, o) in enumerate(P_):
            rx = U['pos'].to(dev) @ M.to(dev) + o.to(dev); tau = ((pp - o.to(dev)).norm(dim=1) + torch.cdist(rx, pp)) / c - t0; x = tau * FS / DEC; i = x.floor().long().clamp(1, nt - 3); f = (x - i).float(); C4 = (-f * (f - 1) * (f - 2) / 6, (f + 1) * (f - 1) * (f - 2) / 2, -(f + 1) * f * (f - 2) / 2, (f + 1) * f * (f - 1) / 6); ii = i[None].expand(nv, -1, -1)
            for j, fr in enumerate(U['f']): g = sum(w[None] * Y[:, :, k, j].gather(2, ii + m) for m, w in zip((-1, 0, 1, 2), C4)); v[:, :, k, j] = (g * torch.polar(torch.ones_like(f), (2 * pi * torch.remainder(fr * tau, 1)).float())[None]).mean(1)
        t = torch.einsum('kq,vpkj->vpqj', B, v); mv[:, c0:c0 + 2500] = ((v - torch.einsum('kq,vpqj->vpkj', B, t)).abs() ** 2).mean((2, 3)) / nf; st0[:, c0:c0 + 2500] = (t[:, :, 0].abs() ** 2).mean(2) / nf
    sm = lambda m: torch.nn.functional.avg_pool1d(m.reshape(nv, *s).flatten(2).transpose(1, 2), 3, 1, 1).transpose(1, 2).reshape(nv, *s); m = torch.where(good[None], sm(mv) / (1 + .02 * torch.where(good[None], sm(st0), torch.zeros(())).amax((2, 3), keepdim=True)), torch.zeros((), device=dev)); out = []
    for w in m: i = int(w.argmax()); u = torch.unravel_index(torch.tensor(i), s); out.append([w.max().item(), q[u].item(), a[u].item(), z[u].item()])
    return out
def lake(seed, YB):
    g = torch.Generator().manual_seed(seed); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); r0, r1 = max(0., YB - 2.6), YB + 1.7; gr = lambda r: math.sqrt(max(0., r * r - (4 - OZ) ** 2)); a, b = gr(r0), gr(r1); wide = rad(35 if YB > 6 else 180); ar = wide * (b * b - a * a); n = int(ar * 900); rr = (a * a + (b * b - a * a) * torch.rand(n, generator=g, dtype=D)).sqrt(); th = wide * (2 * torch.rand(n, generator=g, dtype=D) - 1)
    X = torch.stack([rr * torch.sin(th), rr * torch.cos(th), 4 + .012 * torch.randn(n, generator=g, dtype=D)], 1); A = torch.randn(n, generator=g, dtype=D) * math.sqrt(10 ** -3.8 * ar / max(n, 1)); pos = R.path(R.BOAT['slow drift, 1 cm/s'], g); sg = 1. if u(-1, 1) > 0 else -1.
    while True:
        R0, z0 = YB + u(-.9, .9), u(.5, 3.8)
        if R0 ** 2 - (z0 - OZ) ** 2 > .64: break
    while True:
        kind, L = fish3d.pick(u)
        if L >= .305: break
    d0 = math.sqrt(R0 ** 2 - (z0 - OZ) ** 2); hd, ti = u(-pi, pi), rad(6) * u(-1, 1); di = torch.randn(3, generator=g, dtype=D); di = di / di.norm(); FX = []
    for az in AZ: F = V(d0 * math.sin(rad(az) * sg), d0 * math.cos(rad(az)), z0); p, w = fish3d.make(L, hd, ti, seed, n=6000, view=(-F[0].item(), -F[1].item(), OZ - z0), kind=kind); FX.append((torch.stack([F + p + di * .03 * DT * (k - (NP - 1) / 2) for k in range(NP)]), w))
    t0 = 2 * (YB - 1.5) / c; nt = int(3.5 * 2 / c * FS) // DEC * DEC; gn = torch.Generator().manual_seed(seed + 77); gd = torch.Generator(dev).manual_seed(seed + 99); heard = pos + .03e-3 * torch.randn(NP, 4, generator=gn, dtype=D) * V(1., 1., 1., 0.); out = {}
    for name, U in UNITS.items():
        nc, nb = len(U['pos']), len(U['f']); Y0 = echoes(X, A, U, pos, t0, nt); Y = torch.stack([Y0] + [Y0 + echoes(x, w, U, pos, t0, nt, True) for x, w in FX]); e = torch.randn(nc, nb, 2, generator=gn).to(dev); Y *= torch.polar(10 ** (2 * e[..., 0] / 20), rad(12) * e[..., 1])[None, :, None, :, None]
        for tag, watts in ((name, U['watts']),) + (((name.replace('500 W', 'cut to 4 W'), 4.),) if U['watts'] > 4 else ()):
            s = math.sqrt(nb / 3 * 4 / watts); Z = Y.clone()
            for v in range(len(Z)):
                for c0 in range(0, nc, 12): m = min(12, nc - c0); Z[v, c0:c0 + m] += hiss((m, NP, nb), nt, gd) * s
            out[tag] = movers(Z, dict(U, watts=watts), heard, t0, YB)
    return dict(seed=seed, YB=YB, R0=R0, z0=z0, d0=d0, L=L, sg=sg, out=out)
_SH = None
def hiss(shape, nt, g):  # quiet.noise and quiet.base in one step, on the GPU: same spectrum, same level
    global _SH
    if _SH is None: _SH = torch.stack([Q.SP[f].abs()[k - Q.HB:k + Q.HB] * Q.WIN for f, k in zip(Q.F3, Q.K0)]).mean(0).to(dev).float() * Q.CAL['sig'] * Q.CAL.get('louder', 1.) / math.sqrt(.75) * math.sqrt(Q.NRAW / 2) * math.sqrt(2)
    x = torch.randn(*shape, 2 * Q.HB, dtype=CC, generator=g, device=dev) * _SH; z = torch.zeros(*shape, NF, dtype=CC, device=dev); z[..., :Q.HB] = x[..., Q.HB:]; z[..., -Q.HB:] = x[..., :Q.HB]; return torch.fft.ifft(z)[..., :nt // 2:DEC // 2]
Q.calibrate(); Q.CAL['louder'] = 1.; NFL = sum(Q.CAL['nf']) / 3
def report(R_):
    FT = 3.28084; N = list(R_[0]['out']); O = {}; md = lambda v: sorted(v)[len(v) // 2] if v else float('nan')
    def ok(r, k, i, t): o = r['out'][k][1 + i]; return o[0] > t and abs(o[1] - r['R0']) < .3
    T = {(k, YB): sorted(r['out'][k][0][0] for r in R_ if r['YB'] == YB) for k in N for YB in DIST}; lim = lambda k, YB: T[k, YB][int(.95 * len(T[k, YB]))]; share = lambda k, S: 100 * sum(ok(r, k, i, lim(k, r['YB'])) for r in S for i in range(3)) / max(1, 3 * len(S))
    print(f'\nFish found, {len(R_)} lakes x 3 angles, about 5% false alarms\n{"":30s}' + ''.join(f'{YB * FT:5.0f} ft' for YB in DIST) + ' |  all | top half  bottom half | 0, 5, 9 deg off')
    for k in N:
        S = lambda f: [r for r in R_ if f(r)]; by = [share(k, S(lambda r: r['YB'] == YB)) for YB in DIST]; hi, lo = share(k, S(lambda r: r['z0'] < 2)), share(k, S(lambda r: r['z0'] >= 2)); an = [100 * sum(ok(r, k, i, lim(k, r['YB'])) for r in R_) / len(R_) for i in range(3)]; G = [(r, i) for r in R_ for i in range(3) if ok(r, k, i, lim(k, r['YB']))]; dz = md([abs(r['out'][k][1 + i][3] - r['z0']) * FT for r, i in G]); dx = md([abs(r['d0'] * (math.sin(rad(r['out'][k][1 + i][2])) - math.sin(rad(AZ[i] * r['sg'])))) * FT for r, i in G])
        O[k] = dict(by_distance=by, all=share(k, R_), top=hi, bottom=lo, by_angle=an, depth_ft=dz, side_ft=dx); print(f'{k:30s}' + ''.join(f'{b:7.0f}%' for b in by) + f' | {share(k, R_):3.0f}% |  {hi:3.0f}%      {lo:3.0f}%     | ' + ' '.join(f'{b:3.0f}%' for b in an) + f' | depth off by {dz:.1f} ft, side {dx:.1f} ft')
    json.dump(O, open('results/results_garmin.json', 'w'), indent=1)
if __name__ == '__main__':
    n = int(sys.argv[1]); torch.set_grad_enabled(False); os.makedirs('results', exist_ok=True); log = 'results/garmin_rows.jsonl'; R_ = [json.loads(q) for q in open(log)] if os.path.exists(log) else []; had = {r['seed'] for r in R_}; keep = open(log, 'a'); t0 = time.time()
    for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 0, n):
        for j, YB in enumerate(DIST):
            s = 50000 + 10 * i + j
            if s in had: continue
            r = lake(s, YB); R_.append(r); keep.write(json.dumps(r) + '\n'); keep.flush()
            if len(R_) <= 5 or len(R_) % 10 == 0: print(len(R_), 'of', n * len(DIST), f'{time.time() - t0:.0f} s', flush=True)
    report(R_); print('DONE')
