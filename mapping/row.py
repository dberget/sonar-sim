"""Receivers side by side (how live fish sonars do it) against stacked up and down (how ours is laid out, for mapping). Fish 0 to 10 degrees off to the side, open water over mud, 4 m deep, 10 and 15 m out.
Same total watts for every layout. A bigger strip face is louder and quieter in noise by the usual rule (4.8 dB per 3 times the area), at the price of a narrower view. Boat drifts 1 cm a second, 16 pings in a second, movement as the clue.
Here the software is TOLD the boat's true path for every layout: drift.py showed the mud echo does as well for a stack; that is not yet shown for a row. Usage: python row.py <processes> <practice> <test>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mud, quiet as Q, hdr as H, shake as K, dip as P, fish3d, drift as R, wide as W
from hdr import D, C, c, pi, TA, FH, NH, NF, DF
HB, AZ, DIST = Q.HB, W.AZ, W.DIST; LOW = math.radians(10); PITCH = .0085; ROW = (torch.arange(12, dtype=D) - 5.5) * PITCH; STK = P.ALLR[:6]
SET = {'long': ('stack', .135, 1.6e-3, TA, .045, 1.4e-3), 'short': ('stack', .008, 1.6e-3, TA, .008, 1.4e-3), 'thin': ('row', .008, 1.6e-3, TA, .008, 1.4e-3), 'tall': ('row', .008, .008, LOW, .008, .008)}   # where, sender width and height, aim down, receiver width and height
MID = list(range(3, 9)); LAY = {'now: 6 stacked, long strips': ('long', list(range(6))), '6 stacked, short strips': ('short', list(range(6))), '6 side by side, small strips': ('thin', MID), '6 side by side, 8 mm tall, aimed out': ('tall', MID), '12 side by side, 8 mm tall, aimed out': ('tall', list(range(12)))}
def spots(where, pos): return K.place(STK, pos) if where == 'stack' else K.place(torch.zeros(12, dtype=D), pos) + torch.stack([ROW, 0 * ROW, 0 * ROW], 1)
def field(X, A, pos, T0):  # -> {set: [receiver, band, freq]}
    tx = K.place(torch.zeros(1, dtype=D), pos)[0]; f3 = Q.F3; out = {}; mir = [X * torch.tensor([1., 1., 1 - 2. * s], dtype=D) for s in (0, 1)]
    def leg(o, w, h, aim, ref):
        az = torch.sin(torch.atan2(X[:, 0] - o[0], X[:, 1])); r = []
        for s in (0, 1): L = (mir[s] - o).norm(dim=1); E = torch.atan2(mir[s][:, 2] - o[2], X[:, 1]); r.append((L, [(-.98) ** s * math.sqrt(w * h / ref) * torch.sinc(w * f / c * az) * torch.sinc(h * f / c * torch.sin(E - aim)) * mud.visor(-E, .02 * f / 450e3) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * L / 20) / L for f in f3]))
        return r
    for n, (where, tw, th, aim, rw, rh) in SET.items():
        t = leg(tx, tw, th, aim, .135 * 1.6e-3); rx = spots(where, pos); Z = torch.zeros(len(rx), 3, 2 * HB, dtype=C)
        for m in range(len(rx)):
            h = torch.zeros(3, NH, dtype=D); q = leg(rx[m], rw, rh, aim, .045 * 1.4e-3)
            for Lt, Gt in t:
                for Lr, Gr in q:
                    k = (((Lt + Lr) / c - T0) * FH).round().long(); ok = (k >= 0) & (k < NH); ki = k[ok]
                    for j in range(3): h[j] += torch.bincount(ki, (A * Gt[j] * Gr[j])[ok], NH)
            F = torch.fft.rfft(h)
            for j, f in enumerate(f3): k0 = Q.K0[j]; Z[m, j] = F[j, k0 - HB:k0 + HB] * (Q.SP[f].abs() ** 2)[k0 - HB:k0 + HB] * Q.WIN
        out[n] = Z
    return out
def left(y, where, ix, P_, pts, T0):  # drift.leftovers, for any receiver positions
    V = []
    for k in range(P.NP):
        tx, rx = K.place(torch.zeros(1, dtype=D), P_[k])[0], spots(where, P_[k])[ix]; tau = ((pts - tx).norm(dim=1)[:, None] + (pts[:, None] - rx[None]).norm(dim=2)) / c; i = ((tau[..., None] - T0 + Q.OFF) * NF * DF).round().long().clamp(0, NF - 1); r = torch.arange(len(ix))[None, :, None]; b = Q.base(y[k][ix].to(C)); V.append(torch.stack([b[r, j, i] * torch.exp(2j * pi * Q.K0[j] * DF * (tau - T0))[..., None] for j in range(3)], 2))
    v = torch.stack(V, 1); t = torch.linspace(-1, 1, P.NP, dtype=D); B = torch.linalg.qr(torch.stack([t ** 0, t, t ** 2], 1))[0].to(C); still = torch.einsum('kq,pkrjo->pqrjo', B, v); v = v - torch.einsum('kq,pqrjo->pkrjo', B, still); nf = Q.CAL['nf']; out = {}; S = sum(Q.power(still[:, 0, :, j], 'plain') / nf[j] for j in range(3)) / 3; rr = pts.norm(dim=1); ring = torch.stack([S[(rr - q).abs() < .03].max() for q in rr])
    for how in Q.HOWS: M = sum(Q.power(v[:, k, :, j], how) / nf[j] for k in range(P.NP) for j in range(3)) / (3 * P.NP); out[how, 'raw'] = M; out[how, 'fair'] = M / (1 + .02 * ring)
    return out
def job(a_):
    seed, YB = a_; Q.calibrate(); Q.CAL['louder'] = 1.; g = torch.Generator().manual_seed(seed + 5); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); n = 90000; W_ = 8.; rn = lambda: torch.rand(n, generator=g, dtype=D); T0 = max(0., 2 * (YB - 5.2) / c)
    mx, ma = torch.stack([(rn() - .5) * W_, YB - 5 + 8 * rn(), 4 + .012 * torch.randn(n, generator=g, dtype=D)], 1), torch.randn(n, generator=g, dtype=D) * math.sqrt(10 ** -3.8 * W_ * 8 / n); P_ = R.path(R.BOAT['slow drift, 1 cm/s'], g); sg = 1. if u(-1, 1) > 0 else -1.; d0, z0 = YB + u(-1., 1.), 4 - u(.15, 1.5)
    kind, L = fish3d.pick(u); L = max(L, .2); hd, ti = u(-pi, pi), math.radians(6) * u(-1, 1); di = torch.randn(3, generator=g, dtype=D); di = di / di.norm(); fl = torch.rand(12, 3, 2, generator=g, dtype=D) * 2 - 1; fl = (10 ** (fl[..., 0] / 20) * torch.exp(1j * math.radians(5) * fl[..., 1]))[..., None]; FS = []
    for az in AZ: a = math.radians(az) * sg; F = torch.tensor([d0 * math.sin(a), d0 * math.cos(a), z0], dtype=D); FS.append((F, *fish3d.make(L, hd, ti, seed, n=7000, view=(-F[0].item(), -F[1].item(), .5 - z0), kind=kind)))
    Y = [{n_: [] for n_ in SET} for _ in range(len(AZ) + 1)]
    for k in range(P.NP):
        X0 = field(mx, ma, P_[k], T0)
        for t in range(len(AZ) + 1):
            Xf = field(FS[t - 1][0] + FS[t - 1][1] + di * .03 * P.DT * (k - (P.NP - 1) / 2), FS[t - 1][2], P_[k], T0) if t else None
            for n_ in SET: x = X0[n_] if t == 0 else X0[n_] + Xf[n_]; m = len(x); Y[t][n_].append((x * fl[:m] + Q.noise((m,), g, .75)).to(torch.complex64))
    full = torch.stack(torch.meshgrid(H.YG + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); up = p3[full[:, 1] < 3.9]; nu = (up - torch.tensor([0., d0, z0], dtype=D)).norm(dim=1) < .15
    ad, aa = torch.meshgrid(torch.arange(YB - 1.5, YB + 1.5, .02, dtype=D), torch.arange(-13., 13.1, 1., dtype=D), indexing='ij'); ad, aa = ad.reshape(-1), aa.reshape(-1); ar = torch.deg2rad(aa); side = torch.stack([ad * torch.sin(ar), ad * torch.cos(ar), torch.full_like(ad, 3.2)], 1); rs = (side - torch.tensor([0., 0., .5], dtype=D)).norm(dim=1); res = []
    for ln, (sn, ix) in LAY.items():
        where = SET[sn][0]; pts = up if where == 'stack' else side; M = [left(y[sn], where, ix, P_, pts, T0) for y in Y]; R0 = math.hypot(d0, z0 - .5)
        for key in M[0]:
            hit = []
            for a, m in zip(AZ, M[1:]): nr = nu if where == 'stack' else ((rs - R0).abs() < .15) & ((aa - a * sg).abs() <= 3); v = torch.where(nr, m[key], -1.); i = int(v.argmax()); hit.append([max(0., v[i].item()), abs(aa[i].item() - a * sg) if where == 'row' else None])
            res.append([YB, ln, list(key), seed, M[0][key].max().item(), hit, L])
    return res
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); os.makedirs('results', exist_ok=True); log = 'results/row_rows.jsonl'; rows = [r for q in (open(log) if os.path.exists(log) else []) for r in json.loads(q)]; had = {(r[3], r[0]) for r in rows}; todo = [(s, YB) for s in range(8000, 8000 + nt + N) for YB in DIST if (s, YB) not in had]; keep = open(log, 'a')
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        it = p.imap_unordered(job, todo)
        for i in range(len(todo)):
            res = it.next(timeout=1500); rows += res; keep.write(json.dumps(res) + '\n'); keep.flush()
            if i % 12 == 11: print(i + 1, 'of', len(todo), f'{time.time() - t0:.0f} s', flush=True)
    O = {}; cut = lambda v: sorted(r[4] for r in v)[int(.95 * len(v))]; hit = lambda v, t: [100 * sum(r[5][a][0] > t for r in v) / max(1, len(v)) for a in range(len(AZ))]
    for YB in DIST:
        print(f'== {YB:.0f} m ({YB * 3.28:.0f} ft). Fish found, by degrees off center, at 5% false alarms'); print(' ' * 42, *[f'{a:5.0f}°' for a in AZ], '  width of water covered')
        for ln in LAY:
            G = {}; [G.setdefault(tuple(r[2]), []).append(r) for r in rows if r[0] == YB and r[1] == ln]; tr = {k: [r for r in v if r[3] < 8000 + nt] for k, v in G.items()}; k = max(tr, key=lambda k: sum(hit(tr[k], cut(tr[k])))); v = [r for r in G[k] if r[3] >= 8000 + nt]; h = hit(v, cut(v)); w = 2 * sum((h[a] + h[a + 1]) / 200 * YB * 3.28 * math.radians(AZ[a + 1] - AZ[a]) for a in range(len(AZ) - 1))
            O[f'{YB:.0f} m | {ln}'] = dict(found=h, width_ft=w, rule=k); print(f'  {ln:40s}', *[f'{q:5.0f}%' for q in h], f'  {w:4.1f} ft   ({", ".join(k)})')
    json.dump(O, open('results/results_row.json', 'w'), indent=1); print('DONE')
