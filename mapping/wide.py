"""How far off to the side can a fish be and still get spotted? drift.py and power.py always put it dead center. Here it sits 0 to 10 degrees off to the left or right, and the strips are long or short.
A long strip makes a thin slice, a short strip a wide view. Both sender and receivers count: a wide sender with long receivers is still fairly thin.
Same total watts for every layout, so a short sender is quieter straight ahead (4.8 dB per 3 times shorter) and a short receiver is noisier by the same rule. Open water over mud, 4 m deep, 10 and 15 m out (33, 50 ft),
boat drifting 1 cm a second, 16 pings in a second, 6 receivers over 40 mm, movement as the clue. Wider views also hear more mud, and that is included. Usage: python wide.py <processes> <practice> <test>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mud, quiet as Q, hdr as H, shake as K, dip as P, fish3d, drift as R
from hdr import D, C, c, pi, TA, FH, NH
LAY = {'now: 135 mm sender, 45 mm receivers': (.135, .045, 1), 'one strip: 45 mm sender, 45 mm receivers': (.045, .045, 1), 'medium: 20 mm sender, 20 mm receivers': (.020, .020, 1), 'short sender: 8 mm, 45 mm receivers': (.008, .045, 1), 'all short: 8 mm sender, 8 mm receivers': (.008, .008, 1), 'all short, 10 times the power': (.008, .008, 10)}; AZ = (0., 1., 2., 4., 7., 10.); DIST = (10., 15.); IX = list(range(6)); HB = Q.HB
def field(X, A, tx, rx, T0):  # like focus.field without a boulder, for every layout at once -> [layout, receiver, band, freq]
    out = torch.zeros(len(LAY), len(rx), 3, 2 * HB, dtype=C); ls = list(LAY.values()); pre = []
    side = lambda o, s: (lambda q: (q, (q - o).norm(dim=1)))(X * torch.tensor([1., 1., 1 - 2. * s], dtype=D)); up = lambda q, o, L, j, w: (-.98) ** 0 * torch.sinc(w * Q.F3[j] / c * torch.sin((E := torch.atan2(q[:, 2] - o[2], X[:, 1])) - TA)) * mud.visor(-E, .02 * Q.F3[j] / 450e3) * 10 ** (-.22e-6 * (Q.F3[j] / 1e3) ** 2 * L / 20) / L
    azt = torch.sin(torch.atan2(X[:, 0] - tx[0], X[:, 1])); bt = [[torch.sinc(l[0] * f / c * azt) * math.sqrt(l[2] * l[0] / .135) for f in Q.F3] for l in ls]
    for s in (0, 1): q, L = side(tx, s); pre.append((L, [A * (-.98) ** s * up(q, tx, L, j, 1.6e-3) for j in range(3)]))
    for m in range(len(rx)):
        azr = torch.sin(torch.atan2(X[:, 0] - rx[m, 0], X[:, 1])); h = torch.zeros(len(ls), 3, NH, dtype=D); br = [[torch.sinc(l[1] * f / c * azr) * math.sqrt(l[1] / .045) for f in Q.F3] for l in ls]
        for Lt, G in pre:
            for s in (0, 1):
                q, L = side(rx[m], s); k = (((Lt + L) / c - T0) * FH).round().long(); ok = (k >= 0) & (k < NH); ki = k[ok]
                for j in range(3):
                    g = G[j] * (-.98) ** s * up(q, rx[m], L, j, 1.4e-3)
                    for i in range(len(ls)): h[i, j] += torch.bincount(ki, (g * bt[i][j] * br[i][j])[ok], NH)
        F = torch.fft.rfft(h)
        for j, f in enumerate(Q.F3): k0 = Q.K0[j]; out[:, m, j] = F[:, j, k0 - HB:k0 + HB] * (Q.SP[f].abs() ** 2)[k0 - HB:k0 + HB] * Q.WIN
    return out
def job(a_):
    seed, YB = a_; Q.calibrate(); Q.CAL['louder'] = 1.; g = torch.Generator().manual_seed(seed + 5); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); n = 90000; W_ = 8.; rn = lambda: torch.rand(n, generator=g, dtype=D); T0 = max(0., 2 * (YB - 5.2) / c)
    mx, ma = torch.stack([(rn() - .5) * W_, YB - 5 + 8 * rn(), 4 + .012 * torch.randn(n, generator=g, dtype=D)], 1), torch.randn(n, generator=g, dtype=D) * math.sqrt(10 ** -3.8 * W_ * 8 / n); P_ = R.path(R.BOAT['slow drift, 1 cm/s'], g); sg = 1. if u(-1, 1) > 0 else -1.; d0, z0 = YB + u(-1., 1.), 4 - u(.15, 1.5)
    kind, L = fish3d.pick(u); L = max(L, .2); hd, ti = u(-pi, pi), math.radians(6) * u(-1, 1); di = torch.randn(3, generator=g, dtype=D); di = di / di.norm(); fl = torch.rand(6, 3, 2, generator=g, dtype=D) * 2 - 1; fl = (10 ** (fl[..., 0] / 20) * torch.exp(1j * math.radians(5) * fl[..., 1]))[..., None]; FS = []
    for az in AZ: a = math.radians(az) * sg; F = torch.tensor([d0 * math.sin(a), d0 * math.cos(a), z0], dtype=D); FS.append((F, *fish3d.make(L, hd, ti, seed, n=7000, view=(-F[0].item(), -F[1].item(), .5 - z0), kind=kind)))
    Y = [[[] for _ in LAY] for _ in range(len(AZ) + 1)]
    for k in range(P.NP):
        tx, rx = K.place(torch.zeros(1, dtype=D), P_[k])[0], K.place(P.ALLR[IX], P_[k]); X0 = field(mx, ma, tx, rx, T0)
        for t in range(len(AZ) + 1):
            X = X0 if t == 0 else X0 + field(FS[t - 1][0] + FS[t - 1][1] + di * .03 * P.DT * (k - (P.NP - 1) / 2), FS[t - 1][2], tx, rx, T0)
            for i in range(len(LAY)): Y[t][i].append((X[i] * fl + Q.noise((6,), g, .75)).to(torch.complex64))   # kept small, unpacked one set at a time
    full = torch.stack(torch.meshgrid(H.YG + YB, H.ZG, indexing='ij'), -1).reshape(-1, 2); p3 = torch.cat([torch.zeros(len(full), 1, dtype=D), full], 1); pts = p3[full[:, 1] < 3.9]; near = (pts - torch.tensor([0., d0, z0], dtype=D)).norm(dim=1) < .15; res = []   # a fish off to the side shows up at its own distance and depth
    for i, ln in enumerate(LAY):
        M = []
        for y in Y: z = [Q.base(q.to(C)) for q in y[i]]; M.append(R.leftovers(z, IX, P.lock(z, IX, torch.zeros(P.NP, 4, dtype=D), YB, T0), pts, T0))
        for key in M[0]: res.append([YB, ln, list(key), seed, M[0][key].max().item(), [m[key][near].max().item() if near.any() else 0. for m in M[1:]], L])
    return res
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); t0 = time.time(); nt, N = int(sys.argv[2]), int(sys.argv[3]); os.makedirs('results', exist_ok=True); log = 'results/wide_rows.jsonl'; rows = [r for q in (open(log) if os.path.exists(log) else []) for r in json.loads(q)]; had = {(r[3], r[0]) for r in rows}; todo = [(s, YB) for s in range(7000, 7000 + nt + N) for YB in DIST if (s, YB) not in had]; keep = open(log, 'a')
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        it = p.imap_unordered(job, todo)
        for i in range(len(todo)):
            res = it.next(timeout=900)   # a killed worker would otherwise hang this forever; finished rows are saved, so just run it again
            rows += res; keep.write(json.dumps(res) + '\n'); keep.flush()
            if i % 12 == 11: print(i + 1, 'of', len(todo), f'{time.time() - t0:.0f} s', flush=True)
    O = {}; cut = lambda v: sorted(r[4] for r in v)[int(.95 * len(v))]; hit = lambda v, t: [100 * sum(r[5][a] > t for r in v) / max(1, len(v)) for a in range(len(AZ))]
    for YB in DIST:
        print(f'== {YB:.0f} m ({YB * 3.28:.0f} ft). Fish found, by degrees off center, at 5% false alarms'); print(' ' * 44, *[f'{a:5.0f}°' for a in AZ], '  width of water covered')
        for ln in LAY:
            G = {}; [G.setdefault(tuple(r[2]), []).append(r) for r in rows if r[0] == YB and r[1] == ln]; tr = {k: [r for r in v if r[3] < 7000 + nt] for k, v in G.items()}; k = max(tr, key=lambda k: sum(hit(tr[k], cut(tr[k])))); v = [r for r in G[k] if r[3] >= 7000 + nt]; h = hit(v, cut(v)); w = 2 * sum((h[a] + h[a + 1]) / 200 * YB * 3.28 * math.radians(AZ[a + 1] - AZ[a]) for a in range(len(AZ) - 1))
            O[f'{YB:.0f} m | {ln}'] = dict(found=h, width_ft=w, rule=k); print(f'  {ln:42s}', *[f'{q:5.0f}%' for q in h], f'  {w:4.1f} ft   ({", ".join(k)})')
    json.dump(O, open('results/results_wide.json', 'w'), indent=1); print('DONE')
