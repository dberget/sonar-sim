"""Receiver focusing: stack channels tall, or split them along the boat and re-aim in software? Built from a 12-row, 8-segment fine grid (160 mm tall, 360 mm long, 45 mm pieces),
so every layout hears the very same echoes. Long pieces are sums of short ones, which keeps their real weakness: they only listen well straight ahead.
Rough solid boulder, fish 12 to 60 cm from it in any direction including left and right along the boat. One 135 mm sender, 12 pings, nothing moves. 40 m gets 15 dB more sound.
Settings picked on practice scenes, scored on others, 5% false alarms. Usage: python focus.py <processes> <practice> <test>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mud, quiet as Q, hdr as H
from hdr import D, C, c, pi, TA, FH, NH, DF, NF, lit
F3, HB = Q.F3, Q.HB; ROWS = torch.tensor(Q.tall(), dtype=D); SEG = (torch.arange(8, dtype=D) - 3.5) * .045
R12, R6, R4, R3 = list(range(12)), [0, 2, 4, 7, 9, 11], [0, 4, 7, 11], [0, 5, 11]; cutup = lambda n, k: [list(range(i * k, i * k + k)) for i in range(n)]
LAY = {'12 ch: 12 tall x one 45 mm piece': (R12, [[3]]), '12 ch: 12 tall x one 135 mm bar, fixed aim': (R12, [[2, 3, 4]]), '12 ch: 12 tall x one 360 mm bar, fixed aim': (R12, cutup(1, 8)), '12 ch: 6 tall x 2 pieces of 180 mm': (R6, cutup(2, 4)), '12 ch: 4 tall x 4 pieces of 90 mm, 3 rows': (R3, cutup(4, 2)), '12 ch: 6 tall x 2 pieces of 45 mm, 180 mm apart': (R6, [[1], [5]]),
 '24 ch: 12 tall x 2 pieces of 180 mm': (R12, cutup(2, 4)), '24 ch: 6 tall x 4 pieces of 90 mm': (R6, cutup(4, 2)), '24 ch: 12 tall x 2 pieces of 45 mm, 180 mm apart': (R12, [[1], [5]]), '32 ch: 4 tall x 8 pieces of 45 mm': (R4, cutup(8, 1)), '48 ch: 12 tall x 4 pieces of 90 mm': (R12, cutup(4, 2)), '48 ch: 6 tall x 8 pieces of 45 mm': (R6, cutup(8, 1))}
LAY['12 ch: 3 tall x 4 pieces of 90 mm'] = LAY.pop('12 ch: 4 tall x 4 pieces of 90 mm, 3 rows')
def spots(): yz = Q.bar((ROWS * 1.).tolist()); return torch.cat([SEG.repeat(12)[:, None], yz.repeat_interleave(8, 0)], 1)
def field(parts, a, B, tx, rx, T0):
    out = torch.zeros(len(rx), 3, 2 * HB, dtype=C); h = torch.zeros(3, NH, dtype=D); pre = []
    for P, A, shade in parts:
        if shade: A = A * lit(P, a, B)
        for tu in (0, 1):
            q = P * torch.tensor([1., 1., 1 - 2. * tu], dtype=D); L = (q - tx).norm(dim=1); E = torch.atan2(q[:, 2] - tx[2], P[:, 1]); az = torch.sin(torch.atan2(P[:, 0] - tx[0], P[:, 1])); pre.append((P, L, [A * (-.98) ** tu * torch.sinc(.135 * f / c * az) * torch.sinc(1.6e-3 * f / c * torch.sin(E - TA)) * mud.visor(-E, .02 * f / 450e3) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * L / 20) / L for f in F3]))
    for m in range(len(rx)):
        h.zero_()
        for P, Lt, G in pre:
            az = torch.sin(torch.atan2(P[:, 0] - rx[m, 0], P[:, 1]))
            for ru in (0, 1):
                q = P * torch.tensor([1., 1., 1 - 2. * ru], dtype=D); L = (q - rx[m]).norm(dim=1); E = torch.atan2(q[:, 2] - rx[m, 2], P[:, 1]); k = (((Lt + L) / c - T0) * FH).round().long(); ok = (k >= 0) & (k < NH); k = k[ok]
                for j, f in enumerate(F3): h[j] += torch.bincount(k, (G[j] * (-.98) ** ru * torch.sinc(.045 * f / c * az) * torch.sinc(1.4e-3 * f / c * torch.sin(E - TA)) * mud.visor(-E, .02 * f / 450e3) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * L / 20) / L)[ok], NH)
        S = torch.fft.rfft(h)
        for j, f in enumerate(F3): k0 = Q.K0[j]; out[m, j] = S[j, k0 - HB:k0 + HB] * (Q.SP[f].abs() ** 2)[k0 - HB:k0 + HB] * Q.WIN
    return out
def image(y, rx, tx, pts, T0, how):  # y [channel, band, time]
    tau = ((pts - tx).norm(dim=1)[:, None] + (pts[:, None] - rx[None]).norm(dim=2)) / c; i = ((tau[..., None] - T0 + Q.OFF) * NF * DF).round().long().clamp(0, NF - 1); r = torch.arange(len(rx))[None, :, None]; out = 0.
    for j in range(3): out = out + Q.power(y[r, j, i] * torch.exp(2j * pi * Q.K0[j] * DF * (tau - T0))[..., None], how) / Q.CAL['nf'][j]
    return out
def job(a_):
    seed, YB = a_; Q.calibrate(); Q.CAL['louder'] = 10 ** (-15 / 20) if YB == 40 else 1.; m_, r_, f_, a, B, F0, d, _ = Q.world(seed, YB); g = torch.Generator().manual_seed(seed + 31); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); XM = .012 * YB
    for _ in range(2000):  # fish anywhere around the boulder the sonar can see
        v = torch.randn(3, generator=g, dtype=D); v = v / v.norm(); d = u(.12, .6); F = B + (a + d) * v
        if abs(F[0]) < XM and F[2] < 3.85 and F[2] > 1.5 and lit(F[None], a, B).item(): break
    f_ = (f_[0] - F0 + F, f_[1], 1); rx, T0 = spots(), max(0., 2 * (YB - 5.2) / c); tx = torch.cat([torch.zeros(1, dtype=D), Q.bar([ROWS[-1].item() / 2])[0]]); fl = torch.rand(96, 3, 2, generator=g, dtype=D) * 2 - 1; fl = (10 ** (fl[..., 0] / 20) * torch.exp(1j * math.radians(5) * fl[..., 1]))[..., None]
    X0 = field([m_, r_], a, B, tx, rx, T0); X1 = (X0 + field([f_], a, B, tx, rx, T0)) * fl; X0 = X0 * fl; gn = torch.Generator().manual_seed(seed * 10); y0, y1 = (Q.base(X + Q.noise((96,), gn, 12)) for X in (X0, X1))
    xs = torch.linspace(-XM, XM, 5, dtype=D); P = torch.stack(torch.meshgrid(xs, torch.arange(-1.2, 1.21, .06, dtype=D) + YB, torch.arange(1.9, 3.88, .06, dtype=D), indexing='ij'), -1).reshape(-1, 3); ds = (P - B).norm(dim=1) - a; P = P[(ds > .1) & (ds < .75) & lit(P, a, B)]; near = ((P[:, 1:] - F[1:]).norm(dim=1) < .13) & ((P[:, 0] - F[0]).abs() < max(.1, .3 * XM)); res = []
    for n, (rows, segs) in LAY.items():
        ix = torch.tensor([[r * 8 + s for s in sg] for r in rows for sg in segs]); rr = rx[ix].mean(1); z0, z1 = y0[ix].mean(1), y1[ix].mean(1)
        for how in Q.HOWS: p0, p1 = image(z0, rr, tx, P, T0, how), image(z1, rr, tx, P, T0, how); res.append((YB, n, how, seed, p0.max().item(), p1[near].max().item() if near.any() else 0., d, abs(v[0].item())))
    return res
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); R = {}
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for res in p.imap_unordered(job, [(s, YB) for s in range(1500, 1500 + nt + N) for YB in (10., 20., 40.)]):
            for YB, n, h, *q in res: R.setdefault(YB, {}).setdefault((n, h), []).append(q)
    cut = lambda q: sorted(v[1] for v in q)[int(.95 * len(q))]; hit = lambda q, t: round(100 * sum(v[2] > t for v in q) / max(1, len(q))); O = {}
    for YB in sorted(R):
        print(f'== {YB:.0f} m, {time.time() - t0:.0f} s')
        for n in LAY: tu = {h: [q for q in R[YB][n, h] if q[0] < 1500 + nt] for h in Q.HOWS}; h = max(Q.HOWS, key=lambda h: hit(tu[h], cut(tu[h]))); q = [v for v in R[YB][n, h] if v[0] >= 1500 + nt]; t = cut(q); r = O[f'{YB:.0f} m | {n}'] = dict(found=hit(q, t), beside=hit([v for v in q if v[4] > .5], t), above_or_in_front=hit([v for v in q if v[4] <= .5], t), within_30cm=hit([v for v in q if v[3] < .3], t), beams=h); print(f"  {n:52s} found {r['found']:3d}% | left or right of it {r['beside']:3d}% | above or in front {r['above_or_in_front']:3d}% | within 30 cm {r['within_30cm']:3d}% | {h}")
    json.dump(O, open('results/results_focus.json', 'w'), indent=1); print('DONE')
