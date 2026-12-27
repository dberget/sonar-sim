"""Makes the training and test scenes for votes.py. One recording (four plain senders fired in turn, 12 receivers, 160 mm unit, six 60 kHz bands from 270 to 810 kHz) becomes 32 software views of the same water:
for each band: wide ping, pointed ping, wide + adaptive listening, pointed + adaptive listening, and how well the senders agree; plus two views joining all bands.
Each lake is used with no fish and with fish in three places. Rock kinds: 0 rough boulder, 1 two boulders, 2 blocky with mirror-like faces, 3 boulder in weeds, 4 boulder with sunken branches, 5 to 8 traps made to fool a model. Nothing moves. Usage: python votes_data.py <processes> <folder>"""
import math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mud, quiet as Q, hdr as H, fish3d
from hdr import D, C, c, pi, TA, lit
FB = [270e3, 390e3, 450e3, 510e3, 630e3, 810e3]; FH, NH, NF = 16e6, 2 ** 18, 2 ** 14; DF = FH / NH; HB = int(45e3 / DF); K0 = [int(round(f / DF)) for f in FB]; OFF = Q.OFF; Y, Z = H.YG, H.ZG; GRID = torch.stack(torch.meshgrid(Y, Z, indexing='ij'), -1).reshape(-1, 2); ROW = Q.tall()
_w = lambda f, p: (H.chirp(f).abs() ** p)[int(round(f / H.DF)) + 2 * torch.arange(-HB, HB)] * torch.hann_window(2 * HB, dtype=D); SIG, AMP = [_w(f, 2) for f in FB], [_w(f, 1) for f in FB]
def rods(g, u, YB, n_, where):  # sticks: thin round rods that flash when they happen to lie side-on
    out = []
    for _ in range(n_):
        n = 1500; l, r_ = u(.25, 1.1), u(.004, .03); v = torch.randn(3, generator=g, dtype=D); v = v / v.norm(); e = torch.linalg.qr(torch.stack([v, torch.tensor([.3, 1., .2], dtype=D), torch.tensor([.1, .2, 1.], dtype=D)], 1))[0]; i = torch.arange(1, n + 1, dtype=D); x = ((i * .7548776662466927) % 1 - .5) * l; t = 2 * pi * ((i * .5698402909980532) % 1); m_ = e[:, 1:2].T * torch.cos(t)[:, None] + e[:, 2:3].T * torch.sin(t)[:, None]; P = where() + x[:, None] * v + r_ * m_ + .0006 * torch.randn(n, 3, generator=g, dtype=D); sight = -(P / P.norm(dim=1, keepdim=True)); cs = (m_ * sight).sum(1).clamp(min=0); k = (cs > .02) & (P[:, 2] < 4); out.append((P[k], (.25 * cs * 2 * pi * r_ * l / n / fish3d.LAM)[k], 1, 'scales with pitch'))
    return out
def open_lake(seed, YB, kind):  # no boulder anywhere. 10 plain mud, 11 weed bed, 12 brush pile, 13 drop-off, 14 minnow school
    g = torch.Generator().manual_seed(seed + 5); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); rn = lambda n: torch.rand(n, generator=g, dtype=D); nz = lambda n: torch.randn(n, generator=g, dtype=D); n = 24000; W_, LY = .07 * YB, 8.; y = YB - 5 + LY * rn(n); z = 4 + .012 * nz(n); tilt = torch.ones(n, dtype=D)
    if kind == 13: h, w, y0 = u(.4, 1.1) * (1 if u(-1, 1) > 0 else -1), u(.15, .7), YB + u(-.7, .7); q = torch.sigmoid((y - y0) / w * 4); z = 4 - (h * q if h > 0 else -h * (1 - q)) + .012 * nz(n); tilt = 1 + 2.5 * (4 * q * (1 - q)) * (1 if h > 0 else -.35)   # a face toward the sonar is louder, a face away is quieter
    parts = [(torch.stack([(rn(n) - .5) * W_, y, z], 1), nz(n) * tilt * math.sqrt(10 ** (u(-4.3, -3.3)) * W_ * LY / n), 0)]
    if kind == 11:
        for _ in range(int(u(6, 30))): k = 160; top = u(.3, 1.6); x0, y0, lean = u(-.4, .4), YB + u(-1.2, 1.2), u(-.35, .35); t = rn(k); P = torch.stack([x0 + .015 * nz(k) + .1 * lean * t, y0 + lean * t * top + .015 * nz(k), 4 - top * t], 1); parts.append((P, nz(k) * math.sqrt(10 ** (u(-60, -45) / 10) / k), 0))
    if kind == 14:  # a school of minnows: real fish, but not ones anybody is after. The right answer is "no fish"
        for _ in range(int(u(1, 3.5))): k = int(u(20, 220)); r_ = u(.1, .35); C0 = torch.tensor([0., YB + u(-1., 1.), u(2.4, 3.7)], dtype=D); P = C0 + torch.randn(k, 3, generator=g, dtype=D) * torch.tensor([r_, r_, r_ * .5], dtype=D); L_ = .03 + .04 * rn(k); w = 10 ** ((22.6 * torch.log10(L_ * 100) - 68. - 10 * rn(k)) / 20) * torch.sign(nz(k)); P[:, 2] = P[:, 2].clamp(1.5, 3.95); parts.append((P, w, 0))
    if kind == 12: c0, sp = YB + u(-.7, .7), u(.2, .6); parts += rods(g, u, YB, int(u(6, 18)), lambda: torch.tensor([u(-.2, .2), c0 + u(-sp, sp), u(3.1, 3.95)], dtype=D))
    return parts, [(1e-3, torch.tensor([0., YB, 60.], dtype=D))]
def lake(seed, YB, kind):
    if kind >= 10: return open_lake(seed, YB, kind)
    m, r, _, a, B, *_ = Q.world(seed, YB); g = torch.Generator().manual_seed(seed + 5); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); parts = [m, r]; balls = [(a, B)]
    if kind == 1:
        a2 = u(.15, .4); B2 = torch.tensor([0., YB + (1 if u(-1, 1) > 0 else -1) * (a + a2 + u(-.1, .3)), 4 - .3 * a2], dtype=D); v = torch.randn(3000, 3, generator=g, dtype=D); v = v / v.norm(dim=1, keepdim=True); P = B2 + a2 * v; cs = (-(v * (P / P.norm(dim=1, keepdim=True)))).sum(1).clamp(min=0); k = (P[:, 2] < 4) & (cs > 0); w = cs[k] * torch.randn(int(k.sum()), generator=g, dtype=D); parts.append((P[k], w * math.sqrt(10 ** ((20 * math.log10(a2 / 2) - 4) / 10) / w.pow(2).sum()), 0)); balls.append((a2, B2))
    if kind == 2:
        for _ in range(int(u(2, 5))):  # flat faces: many points moving together
            el = u(.1, 1.3); n = torch.tensor([u(-.15, .15), -math.cos(el), -math.sin(el)], dtype=D); n = n / n.norm(); t = torch.linalg.qr(torch.stack([n, torch.tensor([1., .1, .1], dtype=D), torch.tensor([0., 1., -1.], dtype=D)], 1))[0][:, 1:]; s = u(.04, .15); P = B + a * n + (torch.rand(1500, 2, generator=g, dtype=D) - .5) * s @ t.T; parts.append((P, torch.full((1500,), math.sqrt(10 ** (u(-24, -14) / 10)) / 1500 ** .75, dtype=D), 0))
    if kind == 3: n = 2500; P = torch.stack([(torch.rand(n, generator=g, dtype=D) - .5) * .05 * YB, YB + u(-1., 1.) + (torch.rand(n, generator=g, dtype=D) - .5) * 1.2, 4 - u(.5, 1.2) * torch.rand(n, generator=g, dtype=D)], 1); parts.append((P, torch.randn(n, generator=g, dtype=D) * math.sqrt(10 ** (u(-40, -30) / 10) / n), 1))
    if kind == 4:  # sunken branches: thin rods that flash when they happen to lie side-on
        for _ in range(int(u(2, 7))):
            n = 2500; l, r_ = u(.25, 1.1), u(.006, .03); v = torch.randn(3, generator=g, dtype=D); v = v / v.norm(); e = torch.linalg.qr(torch.stack([v, torch.tensor([.3, 1., .2], dtype=D), torch.tensor([.1, .2, 1.], dtype=D)], 1))[0]; i = torch.arange(1, n + 1, dtype=D); x = ((i * .7548776662466927) % 1 - .5) * l; t = 2 * pi * ((i * .5698402909980532) % 1); m_ = e[:, 1:2].T * torch.cos(t)[:, None] + e[:, 2:3].T * torch.sin(t)[:, None]; P = torch.tensor([u(-.15, .15), YB + u(-1., 1.), u(2.7, 3.9)], dtype=D) + x[:, None] * v + r_ * m_ + .0006 * torch.randn(n, 3, generator=g, dtype=D); sight = -(P / P.norm(dim=1, keepdim=True)); cs = (m_ * sight).sum(1).clamp(min=0); k = (cs > .02) & (P[:, 2] < 4); parts.append((P[k], (.25 * cs * 2 * pi * r_ * l / n / fish3d.LAM)[k], 1, 'scales with pitch'))
    if kind == 5:  # trap: gas bubbles of 1 to 3 mm stuck to a twig, hanging where fish hang
        el = u(.3, 2.2); C0 = B + (a + u(.2, .5)) * torch.tensor([0., -math.cos(el), -math.sin(el)], dtype=D); n = int(u(6, 40)); P = C0 + torch.randn(n, 3, generator=g, dtype=D) * torch.tensor([.04, .015, .05], dtype=D); P[:, 2] = P[:, 2].clamp(max=3.9); parts.append((P, -(.001 + .002 * torch.rand(n, generator=g, dtype=D)) / 2, 1))
    if kind == 6:  # trap: a small rock in front of the big one
        a2 = u(.05, .12); B2 = torch.tensor([u(-.05, .05), YB - a - u(.2, .5), 4 - .5 * a2], dtype=D); v = torch.randn(2500, 3, generator=g, dtype=D); v = v / v.norm(dim=1, keepdim=True); P = B2 + a2 * v; cs = (-(v * (P / P.norm(dim=1, keepdim=True)))).sum(1).clamp(min=0); k = (P[:, 2] < 4) & (cs > 0); w = cs[k] * torch.randn(int(k.sum()), generator=g, dtype=D); parts.append((P[k], w * math.sqrt(10 ** ((20 * math.log10(a2 / 2) - 4) / 10) / w.pow(2).sum()), 0)); balls.append((a2, B2))
    if kind == 7: P, w, _ = parts[1]; Q_ = P.clone(); Q_[:, 2] = 8 - Q_[:, 2]; parts.append((Q_, .32 * w, 0))   # trap: sound that bounces off the rock AND the mud, seen as a rock below the mud
    return parts, balls
def clear(p, balls, gap): return torch.stack([(p - B).norm(dim=1) - a > gap for a, B in balls] + [lit(p, a, B) for a, B in balls]).all(0)
def fish(seed, YB, balls):
    g = torch.Generator().manual_seed(seed); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); a, B = balls[0]
    for _ in range(3000):
        if B[2] > 50: d = u(.05, 1.6); F = torch.tensor([0., YB + u(-1.05, 1.05), 4. - d], dtype=D); break   # anywhere from just off the bottom to well up in the water
        d, th = u(.12, .6), u(-pi, pi); F = torch.tensor([0., YB + (a + d) * math.cos(th), B[2].item() + (a + d) * math.sin(th)], dtype=D)
        if F[2] < 3.85 and F[2] > 2.3 and abs(F[1] - YB) < 1.1 and clear(F[None], balls, .12).item(): break
    kind, L = fish3d.pick(u); yaw, pitch = u(-pi, pi), math.radians(8) * torch.randn(1, generator=g, dtype=D).item(); view = torch.tensor([0., .5], dtype=D) - F[1:]; P, w = fish3d.make(L, yaw, pitch, seed % 100000, view=(0., view[0].item(), view[1].item()), kind=kind); dev = F.device; return (F + P.to(dev), w.to(dev), 1, 'scales with pitch'), F, d, L, yaw, list(fish3d.KIND).index(kind)   # any heading: side-on is about 20 dB louder than end-on
def field(parts, a, B, tx, rx, T0):
    out = torch.zeros(len(tx), len(rx), len(FB), 2 * HB, dtype=C); z3 = lambda q: torch.cat([torch.zeros(len(q), 1, dtype=D), q], 1); t3, r3 = z3(tx), z3(rx); pre = []
    for P, A, shade, *kf in parts:
        if shade: A = A * lit(P, a, B)
        hr = P[:, 1]; az = torch.sin(torch.atan2(P[:, 0], hr)); bm = [A * (f / 450e3 if kf else 1.) * torch.sinc(.15 * f / c * az) ** 2 for f in FB]
        def leg(e, up, el): q = P * torch.tensor([1., 1., 1 - 2. * up], dtype=D); L = (q - e).norm(dim=1); E = torch.atan2(q[:, 2] - e[2], hr); return L, [torch.sinc(el * f / c * torch.sin(E - TA)) * mud.visor(-E, .02 * f / 450e3) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * L / 20) / L * (-.98) ** up for f in FB]
        pre.append(([[leg(e, u, 1.6e-3) for u in (0, 1)] for e in t3], [[leg(e, u, 1.4e-3) for u in (0, 1)] for e in r3], bm))
    for i in range(len(tx)):
        for m in range(len(rx)):
            h = torch.zeros(len(FB), NH, dtype=D)
            for Lt, Lr, bm in pre:
                for tu in (0, 1):
                    for ru in (0, 1):
                        k = (((Lt[i][tu][0] + Lr[m][ru][0]) / c - T0) * FH).round().long(); ok = (k >= 0) & (k < NH); k = k[ok]
                        for j in range(len(FB)): h[j] += torch.bincount(k, (bm[j] * Lt[i][tu][1][j] * Lr[m][ru][1][j])[ok], NH)
            S = torch.fft.rfft(h); out[i, m] = torch.stack([S[j, K0[j] - HB:K0[j] + HB] * SIG[j] for j in range(len(FB))])
    return out
def noise(shape, g, n): s = Q.CAL['sig'] * math.sqrt(H.NRAW / 2 / n); return torch.randn(*shape, len(FB), 2 * HB, dtype=C, generator=g) * s * torch.stack(AMP)
def base(X): Zz = torch.zeros(*X.shape[:-1], NF, dtype=C); Zz[..., :HB] = X[..., HB:]; Zz[..., -HB:] = X[..., :HB]; return torch.fft.ifft(Zz)
def rawcut(X, YB, T0, NFL):  # the echoes themselves around the boulder: [sender, receiver, band, time, real/imaginary], 125 kHz, noise = 1
    y = base(X); i0 = int((2 * (YB - 1.7) / c - T0) * 1e6); y = y[..., i0:i0 + 4864:8] / torch.tensor(NFL, dtype=D)[:, None] ** .5; return torch.view_as_real(y.to(torch.complex64)).clamp(-6e4, 6e4).half().cpu(), i0
def adapt(v):  # same answer as inverting the big matrix, done through the 9 snapshots instead
    M, S = v.shape[1:]; lam = .08 * v.abs().pow(2).sum((1, 2)) / S / M + 1e-30; A = torch.eye(S, dtype=C) + v.mH @ v / S / lam[:, None, None]; b = v.mH.sum(2)[..., None] / math.sqrt(S); q = (b.mH @ torch.linalg.solve(A, b))[:, 0, 0].real; return 1 / ((M - q / lam) / lam).clamp(min=1e-30)
def views(X, tx, rx, YB, T0, NFL):
    y = base(X); p = GRID + torch.tensor([YB, 0.], dtype=D); out = []; W = P = 0.; ri = torch.arange(len(rx))[None, :, None]
    for j in range(len(FB)):
        V = []
        for i in range(len(tx)): tau = ((p - tx[i]).norm(dim=1)[:, None] + (p[:, None] - rx[None]).norm(dim=2)) / c; k = ((tau[..., None] - T0 + OFF) * 1e6).round().long().clamp(0, NF - 1); V.append(y[i, :, j][ri, k] * torch.exp(2j * pi * K0[j] * DF * (tau - T0))[..., None])
        s = torch.stack([v.mean(1) for v in V], 1); w, q = s[:, 1], s.mean(1); W, P = W + w / NFL[j] ** .5, P + q / NFL[j] ** .5; pw = lambda t: t.abs().pow(2).mean(-1) / NFL[j]
        out += [pw(w), pw(q), adapt(V[1]) / NFL[j], adapt(torch.cat(V, 1)) / NFL[j], torch.exp(8 * (q.abs().pow(2).mean(-1) / (s.abs().pow(2).mean((1, 2)) + 1e-30)))]
    out += [W.abs().pow(2).mean(-1), P.abs().pow(2).mean(-1)]; return torch.log(torch.stack(out) + 1e-2).reshape(len(out), len(Y), len(Z)).to(torch.float16)
def job(a_):
    seed, kind, rough, path = a_
    if os.path.exists(path): return
    Q.calibrate(); g = torch.Generator().manual_seed(seed + 9); YB = 8 + 14 * torch.rand(1, generator=g, dtype=D).item(); T0 = max(0., 2 * (YB - 5.2) / c); mid = ROW[-1] / 2; rx, tx = Q.bar(ROW), Q.bar([mid + s for s in Q.TXO]); parts, balls = lake(seed, YB, kind); a, B = balls[0]; u = torch.rand(16, len(FB), 2, generator=g, dtype=D) * 2 - 1; e = 2. if rough else 1.; fl = 10 ** (e * u[..., 0] / 20) * torch.exp(1j * math.radians(5 * e) * u[..., 1]); cal = fl[12:][:, None, :, None] * fl[None, :12, :, None]
    nf = [v.item() / 1 for v in base(noise((64,), torch.Generator().manual_seed(1), 3)).abs().pow(2).mean((0, 2))]; ring = 1 + (.04 * torch.exp(-2j * pi * torch.stack([torch.arange(k - HB, k + HB, dtype=D) * DF for k in K0]) * 2e-4) if kind == 8 else 0.); X0 = field(parts, a, B, tx, rx, T0) * ring; n0 = X0 * cal + noise((4, 12), g, 3); V, T, RW = [views(n0, tx, rx, YB, T0, nf)], [(-9., -9., 0., 0., 0., -1.)], [rawcut(n0, YB, T0, nf)[0]]
    for k in range(3): f_, F, d, L, yaw, sp = fish(seed * 10 + k, YB, balls); n1 = (X0 + field([f_], a, B, tx, rx, T0) * ring) * cal + noise((4, 12), g, 3); V.append(views(n1, tx, rx, YB, T0, nf)); RW.append(rawcut(n1, YB, T0, nf)[0]); T.append((F[1].item() - YB, F[2].item(), d, L, yaw, sp))
    p3 = torch.cat([torch.zeros(len(GRID), 1, dtype=D), GRID + torch.tensor([YB, 0.], dtype=D)], 1); roi = (clear(p3, balls, .1) & (GRID[:, 1] < 3.88)).reshape(len(Y), len(Z)); torch.save(dict(raw=torch.stack(RW), i0=rawcut(n0, YB, T0, nf)[1], T0=T0, x=torch.stack(V).cpu(), fish=torch.tensor(T, device='cpu'), roi=roi.cpu(), YB=YB, kind=kind, rough=rough, seed=seed), path + '.tmp'); os.replace(path + '.tmp', path)
SETS = [('train', 10000, 360, None, 0), ('check', 20000, 60, None, 0), ('limit', 30000, 100, None, 0), ('test', 40000, 100, None, 0), ('blocky', 50000, 60, 2, 0), ('weeds', 60000, 60, 3, 0), ('sloppy', 70000, 60, None, 1), ('bubbles', 80000, 48, 5, 0), ('cobble', 81000, 48, 6, 0), ('corner', 82000, 48, 7, 0), ('ringing', 83000, 48, 8, 0)]   # kinds 2, 3 and the traps 5 to 8 are never trained on
if __name__ == '__main__':
    import torch.multiprocessing as mp; d = sys.argv[2]; WIDE = len(sys.argv) > 3; os.makedirs(d, exist_ok=True); t0 = time.time(); todo = [(s0 + i, [0, 1, 4][i % 3] if k is None else k, r, f'{d}/{n}-{i:04d}.pt') for n, s0, N, k, r in SETS for i in range(N)]
    if WIDE and sys.argv[3] == 'traps': todo = [q for q in todo if q[1] in (5, 6, 7, 8)]
    elif WIDE: todo = [(s0 + i, 10 + i % 4, r, f'{d}/{n}-w{i:04d}.pt') for n, s0, N, r in [('train', 110000, 640, 0), ('check', 120000, 60, 0), ('limit', 130000, 120, 0), ('open', 140000, 160, 0)] for i in range(N)]   # lakes with no boulder
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for i, _ in enumerate(p.imap_unordered(job, todo)):
            if i % 80 == 79: print(i + 1, 'of', len(todo), f'{time.time() - t0:.0f} s', flush=True)
    print('DONE')
