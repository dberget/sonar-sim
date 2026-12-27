"""Can software cancel the boat's motion using only the bottom's echo? 12 pings, 60 ms apart, from four senders taking turns, 12 receivers on a 160 mm unit, fish beside a rough boulder.
The unit really moves between pings (toward, up, along, roll) and echoes are recomputed at each true position. Software gets no motion sensor. It lines each ping up on the bottom around the boulder,
solving for in-out, up-down and roll. It is told the bottom is flat at 4 m, as if already mapped. Then it builds the quiet zone in software. Usage: python shake.py <processes> <practice> <test>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import quiet as Q, hdr as H, focus as Fo
from hdr import D, C, c, pi, TA, NF, DF, lit
ROW = torch.tensor(Q.tall(), dtype=D) / 1e3; ROW = ROW - ROW[-1] / 2; SND = torch.tensor(Q.TXO, dtype=D) / 1e3; CEN = torch.tensor([-.04, .57], dtype=D); DT = .06; F3 = Q.F3
CASES = {'dead still': (0., 0., 0., 0., 0.), 'on a dock: 1 mm sway': (0., 0., 0., .001, 0.), 'drifting boat': (.05, .02, 1., .001, 0.), 'drifting boat, fish swimming 5 cm/s': (.05, .02, 1., .001, .05)}
def place(s, o):  # spots along the bar -> lake, for offset (along, in-out, down, roll)
    a = TA + o[3]; return torch.stack([torch.zeros_like(s) + o[0], CEN[0] + o[1] - s * torch.sin(a), CEN[1] + o[2] + s * torch.cos(a)], 1)
def track(v, g):  # 12 true positions
    r = lambda: torch.randn(1, generator=g, dtype=D).item(); sg = lambda: 1. if r() > 0 else -1.; t = torch.arange(12, dtype=D) * DT; vy, vz, vr, sw = v[:4]; f, p = .8 + .3 * r() * .5, r() * 3; w = torch.sin(2 * pi * f * t + p) - math.sin(p)
    return torch.stack([sg() * vy * t, sg() * vy * t + sw * w, sg() * vz * t + .5 * sw * w, math.radians(1) * (sg() * vr * t) + (.05 if sw else 0.) * math.radians(1) * w], 1)
def look(y, k, pos, p, T0, off=None):  # ping k lined up on points p, assuming position pos. -> [point, receiver, band, offset]
    tx, rx = place(SND[k % 4:k % 4 + 1], pos)[0], place(ROW, pos); tau = ((p - tx).norm(dim=1)[:, None] + (p[:, None] - rx[None]).norm(dim=2)) / c; o = torch.zeros(1, dtype=D) if off is None else off; i = ((tau[..., None] - T0 + o) * NF * DF).round().long().clamp(0, NF - 1); r = torch.arange(len(rx))[None, :, None]; return torch.stack([y[k][r, j, i] * torch.exp(2j * pi * Q.K0[j] * DF * (tau - T0))[..., None] for j in range(3)], 2)
def relock(y, YB, T0):  # try it with the boat assumed to keep its speed, then without, and keep whichever lines the mud up better
    a, b = lock(y, YB, T0, True)
    if b > .7: return a
    a2, b2 = lock(y, YB, T0, False); return a2 if b2 > b else a
def lock(y, YB, T0, coast):  # no motion sensor: solve each ping's position from the bottom echo alone
    yy = torch.arange(YB - 4.6, YB - 1., .012, dtype=D)[:288]; p = torch.stack([torch.zeros_like(yy), yy, torch.full_like(yy, 4.)], 1); u = p[:, 1:] - CEN; u = u / u.norm(dim=1, keepdim=True); kw = torch.tensor([2 * pi * Q.K0[j] * DF / c for j in range(3)], dtype=D); bar_ = torch.tensor([-math.sin(TA), math.cos(TA)], dtype=D); nrm = torch.tensor([-math.cos(TA), -math.sin(TA)], dtype=D); un = u @ nrm
    pos = torch.zeros(12, 4, dtype=D); ref = look(y, 0, pos[0], p, T0)[..., 0]; NB = 12; nb = len(p) // NB; cutb = lambda v: v[:nb * NB].reshape(NB, nb, *v.shape[1:]); dr = torch.arange(-.006, .00601, .0002, dtype=D); acc = ref.clone(); cosd = u[:, 0]
    for rnd in range(2):
        for k in range(1 if rnd == 0 else 0, 12):
            if rnd == 0: pos[k] = pos[k - 1] + ((pos[k - 1] - pos[k - 2]) if k > 1 and coast else 0)
            z0 = look(y, k, pos[k], p, T0)[..., 0]
            for it in range(6 if rnd == 0 else 3):
                z = look(y, k, pos[k], p, T0)[..., 0]; R = acc - (z0 if rnd else 0); x = z * R.conj()
                if rnd == 0 and it < 2: s = x / (cutb(z.abs() ** 2).sum(1) * cutb(R.abs() ** 2).sum(1) + 1e-30).sqrt().repeat_interleave(nb, 0)[:len(p)] if len(p) == nb * NB else x; s = s.sum(1); J = torch.stack([(s * torch.exp(-2j * d * cosd[:, None] * kw[None])).sum().abs() for d in dr]); pos[k, 1] += dr[J.argmax()]; continue
                b = cutb(x).sum(1); gam = (b.abs() / (cutb(z.abs() ** 2).sum(1) * cutb(R.abs() ** 2).sum(1) + 1e-30).sqrt()).clamp(max=.995); w = (2 * nb * gam ** 2 / (1 - gam ** 2)) * (gam > .4); ph = torch.angle(b); U = cutb(u).mean(1); N = cutb(un).mean(1); s_ = ROW + SND[k % 4]
                G = torch.stack([(2 * U[:, 0])[:, None, None].expand(NB, 12, 3), (2 * U[:, 1])[:, None, None].expand(NB, 12, 3), (N[:, None] * s_[None])[..., None].expand(NB, 12, 3)], -1) * kw[None, None, :, None]; G = G.reshape(-1, 3); w = w.reshape(-1).clamp(max=30.) / 6; M_ = (G * w[:, None]).T @ G + torch.diag(torch.tensor([.002, .002, .002], dtype=D) ** -2); pos[k, 1:] += torch.linalg.solve(M_, (G * w[:, None]).T @ ph.reshape(-1)).clamp(-.004, .004)
            if rnd == 0: acc = acc + look(y, k, pos[k], p, T0)[..., 0]
        acc = sum(look(y, k, pos[k], p, T0)[..., 0] for k in range(12))
    L = [look(y, k, pos[k], p, T0)[..., 0] for k in range(12)]; A = sum(L) / 12; return pos, min((l.conj() * A).sum().abs().item() / (l.abs().pow(2).sum() * A.abs().pow(2).sum()).sqrt().item() for l in L)
def software(y, pos, pts, T0, how):  # line up, average each sender's 3 pings, then one big adaptive picture over 4 senders x 12 receivers
    v = torch.cat([sum(look(y, k, pos[k], pts, T0, Q.OFF) for k in range(i, 12, 4)) / 3 for i in range(4)], 1); return sum(Q.power(v[:, :, j], how) / Q.CAL['nf'][j] for j in range(3))
def simple(y, pts, T0, how): return sum(Q.power(look(y, k, torch.zeros(4, dtype=D), pts, T0, Q.OFF)[:, :, j], how) / Q.CAL['nf'][j] for k in range(12) for j in range(3))
def job(a_):
    seed, cn, YB = a_; Q.calibrate(); Q.CAL['louder'] = 1.; m_, r_, f_, a, B, F, d, _ = Q.world(seed, YB); T0 = max(0., 2 * (YB - 5.2) / c); g = torch.Generator().manual_seed(seed + 77); P_ = track(CASES[cn], g); vf = torch.randn(3, generator=g, dtype=D); vf = vf / vf.norm() * CASES[cn][4]; fl = torch.rand(16, 3, 2, generator=g, dtype=D) * 2 - 1; fl = (10 ** (fl[..., 0] / 20) * torch.exp(1j * math.radians(5) * fl[..., 1]))[..., None]; Y0, Y1 = [], []
    for k in range(12): tx, rx = place(SND[k % 4:k % 4 + 1], P_[k])[0], place(ROW, P_[k]); X = Fo.field([m_, r_], a, B, tx, rx, T0); fp = (f_[0] + vf * DT * (k - 5.5), f_[1], 1); cal = fl[:12] * fl[12 + k % 4]; Y0.append(Q.base(X * cal + Q.noise((12,), g, 1))); Y1.append(Q.base((X + Fo.field([fp], a, B, tx, rx, T0)) * cal + Q.noise((12,), g, 1)))
    full = torch.stack(torch.meshgrid(H.YG + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); ds = (p3 - B).norm(dim=1) - a; pts = p3[(ds > .1) & (ds < .75) & (full[:, 1] < 3.88) & lit(p3, a, B)]; near = (pts - F).norm(dim=1) < .13; res = []; E = {}
    for tag, y in ((0, Y0), (1, Y1)):
        L = relock(y, YB, T0); e = L - P_; e = e - e.mean(0); E[tag] = (e[:, 1].std().item() * 1e3, e[:, 2].std().item() * 1e3, math.degrees(e[:, 3].std().item())); z = torch.zeros(12, 4, dtype=D); tr = P_.clone()
        for how in Q.HOWS:
            for n, v in (('no lining up, just add the loudness', simple(y, pts, T0, how)), ('software quiet zone, motion ignored', software(y, z, pts, T0, how)), ('software quiet zone, locked on the bottom', software(y, L, pts, T0, how)), ('software quiet zone, told the true motion', software(y, tr, pts, T0, how))): res.append((cn, YB, n, how, seed, tag, v.max().item() if tag == 0 else (v[near].max().item() if near.any() else 0.)))
    return res, (cn, YB, *E[1])
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); R = {}; EE = {}
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for res, e in p.imap_unordered(job, [(s, cn, YB) for s in range(2500, 2500 + nt + N) for YB in (10., 20.) for cn in CASES]):
            EE.setdefault(e[:2], []).append(e[2:])
            for cn, YB, n, h, seed, tag, v in res: R.setdefault((cn, YB, n, h), {}).setdefault(seed, [0, 0])[tag] = v
    cut = lambda q: sorted(v[0] for v in q)[int(.95 * len(q))]; hit = lambda q: round(100 * sum(v[1] > cut(q) for v in q) / len(q)); O = {}
    for YB in (10., 20.):
        for cn in CASES:
            e = sorted(EE[cn, YB]); md = [sorted(v[i] for v in e)[len(e) // 2] for i in range(3)]; print(f'== {YB:.0f} m, {cn}, {time.time() - t0:.0f} s. Position left over after locking: {md[0]:.2f} mm in-out, {md[1]:.2f} mm up-down, {md[2]:.3f} deg roll')
            for n in dict.fromkeys(k[2] for k in R): sp = {h: ([v for s, v in R[cn, YB, n, h].items() if s < 2500 + nt], [v for s, v in R[cn, YB, n, h].items() if s >= 2500 + nt]) for h in Q.HOWS}; h = max(Q.HOWS, key=lambda h: hit(sp[h][0])); r = hit(sp[h][1]); O[f'{YB:.0f} m | {cn} | {n}'] = dict(found=r, beams=h); print(f'  {n:46s} found {r:3d}% | {h}')
    json.dump(O, open('results/results_shake.json', 'w'), indent=1); print('DONE')
