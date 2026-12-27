"""Lower the unit while it pings and let software join the pings into one tall receiver. 16 pings in about a second, one plain sender, same total sound as before.
Asks: how far must it be lowered, how exactly must its position be known, and does a swimming fish spoil it? Rough boulder, fish 12 to 60 cm away. 40 m gets 15 dB more sound.
Usage: python dip.py <processes> <practice> <test>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import quiet as Q, hdr as H, focus as Fo, shake as K
from hdr import D, C, c, pi, TA, NF, DF, lit
NP = 16; DT = .06; SMALL = torch.tensor([0, 6.75, 13, 21.5, 31, 40.5], dtype=D) / 1e3; SMALL = SMALL - SMALL.mean(); ALLR = torch.cat([SMALL, K.ROW]); UNIT = {'small unit, 6 receivers, 40 mm': list(range(6)), 'tall unit, 12 receivers, 160 mm': list(range(6, 18))}; SPAN = [0., .2, .6]; KNOW = ['told the exact position', 'locked on the bottom echo']; OFFS = torch.arange(-7, 8, dtype=D) * 12e-6; VEL = torch.arange(-.05, .05001, .0017, dtype=D)
def poses(h): o = torch.zeros(NP, 4, dtype=D); o[:, 2] = -.2 + h * torch.arange(NP, dtype=D) / (NP - 1); return o   # the plan: lowered at a steady speed
def wobble(g):  # what a hand on a rope or pole really does
    t = torch.arange(NP, dtype=D) * DT; u = lambda: torch.rand(1, generator=g, dtype=D).item() * 2 - 1; w = lambda a: a * (torch.sin(2 * pi * (.9 + .4 * u()) * t + (p := 3 * u())) - math.sin(p)); return torch.stack([w(.003), .02 * u() * t + w(.002), w(.005), math.radians(1) * w(.3)], 1)
def lock(y, ix, plan, YB, T0):  # knows only the planned path; corrects each ping against the four before it, using mud in front of the boulder
    yy = torch.arange(YB - 4.6, YB - 1., .012, dtype=D)[:288]; p = torch.stack([torch.zeros_like(yy), yy, torch.full_like(yy, 4.)], 1); kw = torch.tensor([2 * pi * Q.K0[j] * DF / c for j in range(3)], dtype=D); pos = plan.clone(); NB, nb, R_ = 12, 24, len(ix); cut = lambda v: v.reshape(NB, nb, *v.shape[1:]); see = lambda k: gather1(y[k], ix, pos[k], p, T0); done = [see(0)]; dr = torch.arange(-.006, .00601, .0002, dtype=D); nrm = torch.tensor([-math.cos(TA), -math.sin(TA)], dtype=D)
    for k in range(1, NP):
        pos[k] = pos[k - 1] + plan[k] - plan[k - 1] + ((pos[k - 1] - plan[k - 1]) - (pos[k - 2] - plan[k - 2]) if k > 1 else 0); ref = sum(done[-4:]); start = pos[k].clone(); u = p[:, 1:] - K.CEN - pos[k, 1:3]; u = u / u.norm(dim=1, keepdim=True); U, N = cut(u).mean(1), cut(u @ nrm).mean(1); best = None
        def fit(shift):
            pos[k] = start; pos[k, 1] += shift
            for _ in range(4):
                z = see(k); b = cut(z * ref.conj()).sum(1); gam = (b.abs() / (cut(z.abs() ** 2).sum(1) * cut(ref.abs() ** 2).sum(1) + 1e-30).sqrt()).clamp(max=.995); w = (2 * nb * gam ** 2 / (1 - gam ** 2)).clamp(max=180.) / 6 * (gam > .25); G = torch.stack([(2 * U[:, 0])[:, None, None].expand(NB, R_, 3), (2 * U[:, 1])[:, None, None].expand(NB, R_, 3), (N[:, None] * ALLR[ix][None])[..., None].expand(NB, R_, 3)], -1) * kw[None, None, :, None]; G = G.reshape(-1, 3); w = w.reshape(-1); pos[k, 1:] += torch.linalg.solve((G * w[:, None]).T @ G + torch.diag(torch.tensor([.002, .002, .002], dtype=D) ** -2), (G * w[:, None]).T @ torch.angle(b).reshape(-1)).clamp(-.003, .003)
            z = see(k); return (cut(z * ref.conj()).sum(1).sum(1).abs().sum() / (cut(z.abs() ** 2).sum(1).sum(1) * cut(ref.abs() ** 2).sum(1).sum(1)).sqrt().sum()).item(), pos[k].clone(), z
        z = see(k); x = z * ref.conj(); x = (x / (cut(z.abs() ** 2).sum(1) * cut(ref.abs() ** 2).sum(1) + 1e-30).sqrt().repeat_interleave(nb, 0)).sum(1); J = torch.stack([(x * torch.exp(-2j * d * u[:, :1] * kw[None])).sum().abs() for d in dr]); top = [i for i in J.argsort(descending=True).tolist() if 0 < i < len(dr) - 1 and J[i] >= J[i - 1] and J[i] >= J[i + 1]][:3] or [int(J.argmax())]
        _, pos[k], z = max((fit(dr[i]) for i in top), key=lambda q: q[0]); done.append(z)
    return pos
def gather1(yk, ix, pos, p, T0, off=None):
    tx, rx = K.place(torch.zeros(1, dtype=D), pos)[0], K.place(ALLR[ix], pos); tau = ((p - tx).norm(dim=1)[:, None] + (p[:, None] - rx[None]).norm(dim=2)) / c; o = torch.zeros(1, dtype=D) if off is None else off; i = ((tau[..., None] - T0 + o) * NF * DF).round().long().clamp(0, NF - 1); r = torch.tensor(ix)[None, :, None]; v = torch.stack([yk[r, j, i] * torch.exp(2j * pi * Q.K0[j] * DF * (tau - T0))[..., None] for j in range(3)], 2); return v[..., 0] if off is None else v
SEARCH = False   # following a fish's speed raised false alarms more than it helped
HOW = ('join pings', 'join pings, adaptive receivers') + (('join pings, search speeds', 'join pings, adaptive, search speeds') if SEARCH else ())
def pictures(y, ix, pos, p, T0):
    v = torch.stack([gather1(y[k], ix, pos[k], p, T0, OFFS) for k in range(NP)], 1); nf = Q.CAL['nf']; t = (torch.arange(NP, dtype=D) - (NP - 1) / 2) * DT; kw = torch.tensor([2 * pi * Q.K0[j] * DF / c for j in range(3)], dtype=D); out = {}; S = v.mean(2); ad = lambda x: sum(Q.power(x[:, :, j], 'adaptive') / nf[j] for j in range(3)); pl = lambda x: sum(x[:, j].abs().pow(2).mean(-1) / nf[j] for j in range(3)); out[HOW[0]] = pl(S[..., 3:12].mean(1)); out[HOW[1]] = ad(v[..., 3:12].mean(1)); M1, M2 = out[HOW[0]], out[HOW[1]]
    if not SEARCH: return {h: out[h] for h in HOW}
    for q in VEL:  # follow a fish moving toward or away at this speed
        if abs(q) < 1e-4: continue
        s0 = (2 * q * t / c / 12e-6).round().long(); ph = torch.exp(2j * q * t[:, None] * kw[None]); M1 = torch.maximum(M1, pl(sum(S[:, k, :, 3 + s0[k]:12 + s0[k]] * ph[k][None, :, None] for k in range(NP)) / NP)); M2 = torch.maximum(M2, ad(sum(v[:, k, :, :, 3 + s0[k]:12 + s0[k]] * ph[k][None, None, :, None] for k in range(NP)) / NP))
    out[HOW[2]], out[HOW[3]] = M1, M2; return out
def job(a_):
    seed, YB, h = a_; Q.calibrate(); Q.CAL['louder'] = 10 ** (-15 / 20) if YB == 40 else 1.; m_, r_, f_, a, B, F, d, _ = Q.world(seed, YB); T0 = max(0., 2 * (YB - 5.2) / c); g = torch.Generator().manual_seed(seed + 11); fl = torch.rand(18, 3, 2, generator=g, dtype=D) * 2 - 1; fl = (10 ** (fl[..., 0] / 20) * torch.exp(1j * math.radians(5) * fl[..., 1]))[..., None]; plan = poses(h); P_ = plan + wobble(g); P_[0] = plan[0]; vf = torch.randn(3, generator=g, dtype=D); vf = vf / vf.norm() * .03; Y = {0: [], 1: [], 2: []}; n1 = 12 / NP
    for k in range(NP):
        tx, rx = K.place(torch.zeros(1, dtype=D), P_[k])[0], K.place(ALLR, P_[k]); X = Fo.field([m_, r_], a, B, tx, rx, T0)
        for tag, sh in ((0, None), (1, 0.), (2, 1.)): x = X if sh is None else X + Fo.field([(f_[0] + sh * vf * DT * (k - (NP - 1) / 2), f_[1], 1)], a, B, tx, rx, T0); Y[tag].append(Q.base(x * fl + Q.noise((18,), g, n1)))
    full = torch.stack(torch.meshgrid(H.YG + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); ds = (p3 - B).norm(dim=1) - a; pts = p3[(ds > .1) & (ds < .75) & (full[:, 1] < 3.88) & lit(p3, a, B)]; near = (pts - F).norm(dim=1) < .13; res = []
    for un, ix in UNIT.items():
        for kn in KNOW:
            S = {t: pictures(y, ix, P_ if kn == KNOW[0] else lock(y, ix, plan, YB, T0), pts, T0) for t, y in Y.items()}
            for w in HOW: res.append((YB, h, un, kn, w, seed, S[0][w].max().item(), *((S[t][w][near].max().item() if near.any() else 0.) for t in (1, 2)), d))
    return res
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); R = {}
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        todo = [(s, YB, h) for s in range(3500, 3500 + nt + N) for YB in (20., 40.) for h in SPAN]; log = 'results/dip_rows.jsonl'; done = [json.loads(q) for q in open(log)] if os.path.exists(log) else []; had = {(q[0][5], q[0][0], q[0][1]) for q in done}; todo = [t for t in todo if t not in had]; keep = open(log, 'a')   # every finished scene is saved, so a stopped run picks up where it left off
        def rows():
            yield from done
            for i, q in enumerate(p.imap_unordered(job, todo)):
                keep.write(json.dumps(q) + '\n'); keep.flush()
                if i % 20 == 19: print(i + 1, 'of', len(todo), f'{time.time() - t0:.0f} s', flush=True)
                yield q
        for res in rows():
            for YB, h, un, kn, w, *q in res: R.setdefault((YB, un, h, kn), {}).setdefault(w, []).append(q)
    cut = lambda q: sorted(v[1] for v in q)[int(.95 * len(q))]; hit = lambda q, t, i: round(100 * sum(v[i] > t for v in q) / max(1, len(q))); O = {}; print(f'{time.time() - t0:.0f} s')
    for YB in (20., 40.):
        for un in UNIT:
            print(f'== {YB:.0f} m, {un}')
            for h in SPAN:
                for kn in KNOW:
                    if (YB, un, h, kn) not in R: continue
                    V = R[YB, un, h, kn]; tu = {w: [q for q in v if q[0] < 3500 + nt] for w, v in V.items()}; w = max(HOW, key=lambda w: hit(tu[w], cut(tu[w]), 2) + hit(tu[w], cut(tu[w]), 3)); q = [v for v in V[w] if v[0] >= 3500 + nt]; t = cut(q); r = O[f'{YB:.0f} m | {un} | lowered {h} m | {kn}'] = dict(still=hit(q, t, 2), swimming=hit(q, t, 3), merge=w); print(f"  lowered {h * 100:3.0f} cm, {kn:24s} still fish found {r['still']:3d}% | swimming 3 cm/s {r['swimming']:3d}% | {w}")
    json.dump(O, open('results/results_dip.json', 'w'), indent=1); print('DONE')
