"""Let a search design the receiver, graded only on FISH: find them anywhere from straight ahead to 10 degrees either side, 33 and 50 ft out, over mud, from a boat drifting 1 cm a second, by their movement.
The face is 160 tiles of 4 x 4 mm (80 mm across, 32 mm tall; FACE=40x4 makes it 160 by 16 mm), aimed 10 degrees down. Each lake records every tile's echoes once. A receiver strip is any block of tiles summed, as a real strip sums what hits it,
so thousands of layouts hear the very same lakes. One sender, three sizes to choose from, same watts. BANDS=1 puts all the sound in the 450 kHz range, the only one cheap strips make well. Every channel gets its own random error (2 dB, 12 degrees) and the boat path is known to .03 mm.
Keeps the best design for each number of channels and each style (row, stack, block), then examines winners on lakes the search never saw. Limits: one sender spot, face size, sonar told the boat's path, open water, one fish.
Usage: python design.py <folder for lakes> <search lakes> <exam lakes> <minutes to search>"""
import json, math, os, random, sys, time
import torch
import mud, quiet as Q, dip as P, fish3d, drift as R
from hdr import D, pi, NF, DF
c = 1480.; NX, NY = map(int, os.environ.get('FACE', '20x8').split('x')); BANDS = [int(q) for q in os.environ.get('BANDS', '012')]; T4, AIM = .004, math.radians(10); NP, DT = P.NP, P.DT; AZ = (0., 3., 6., 10.); SND = {'8 mm wide': .008, '20 mm wide': .020, '45 mm wide': .045}; FS = 2e6; DEC = 8; OY, OZ = -.04, .57
F0 = [k * DF for k in Q.K0]; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; CC = torch.complex64
TX, TY = torch.meshgrid((torch.arange(NX, dtype=D) - (NX - 1) / 2) * T4, (torch.arange(NY, dtype=D) - (NY - 1) / 2) * T4, indexing='ij'); TILE = torch.stack([TX.reshape(-1), TY.reshape(-1)], 1)   # across, along the tilted face
def place(q, o):  # spots on the face (across, down the face) -> lake, for boat offset (along, in-out, down, roll)
    a = AIM + o[3]; return torch.stack([q[:, 0] + o[0], OY + o[1] - q[:, 1] * torch.sin(a), OZ + o[2] + q[:, 1] * torch.cos(a)], 1)
def env():  # pulse shape after compression, at 2 MHz
    x = torch.stack([(Q.SP[f].abs() ** 2)[k - Q.HB:k + Q.HB] * Q.WIN for f, k in zip(Q.F3, Q.K0)]).to(torch.complex128); z = torch.zeros(3, 2 * NF, dtype=torch.complex128); z[:, :Q.HB] = x[:, Q.HB:]; z[:, -Q.HB:] = x[:, :Q.HB]; z = torch.fft.ifft(z) * 2; n = 320; return torch.cat([z[:, -n:], z[:, :n]], 1)
def echoes(X, A, pos, t0, nt, g, tile=TILE, size=(T4, T4), senders=None):  # -> [sender, tile, ping, band, time at 250 kHz]
    X, A = X.to(dev), A.to(dev); sw = list((senders or SND).values()); ns, f3 = len(sw), Q.F3; out = []; n = g.shape[1] // 2; G = torch.fft.fft(g.to(dev), nt + 2 * n)
    for k in range(NP):
        x = X if X.dim() == 2 else X[k]; tx = place(torch.zeros(1, 2, dtype=D), pos[k])[0].to(dev); rx = place(tile, pos[k]).to(dev); H_ = torch.zeros(len(tile) * nt, ns * 3, dtype=CC, device=dev)
        def leg(o, w, h, s, ref):
            y = x * torch.tensor([1., 1., 1 - 2. * s], dtype=D, device=dev); v = y - o; L = v.norm(dim=-1); E = torch.atan2(v[..., 2], x[:, 1]); az = torch.sin(torch.atan2(x[:, 0] - o[..., 0], x[:, 1]))
            return L, lambda f, w=w: ((-.98) ** s * math.sqrt(w * h / ref) * torch.sinc(w * f / c * az) * torch.sinc(h * f / c * torch.sin(E - AIM)) * mud.visor(-E, .02 * f / 450e3) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * L / 20) / L).float()
        for s in (0, 1):
            Lt, gt = leg(tx, .008, .008, s, .135 * 1.6e-3); Gt = torch.stack([gt(f, w) for w in sw for f in f3], 1) * A.float()[:, None]
            for i in range(0, len(tile), 16):
                o = rx[i:i + 16, None]; m = len(o)
                for r in (0, 1):
                    Lr, gr = leg(o, size[0], size[1], r, .045 * 1.4e-3); tau = (Lt + Lr) / c - t0; b = (tau * FS).floor().long(); ok = (b >= 0) & (b < nt - 1); ti, pi_ = ok.nonzero(as_tuple=True); ta = tau[ok]; am = torch.stack([gr(f)[ok] for f in f3], 1); ph = torch.stack([torch.polar(torch.ones_like(ta), -2 * pi * torch.remainder(f * ta, 1)) for f in F0], 1).to(CC) * am
                    fr = (ta * FS - b[ok]).float()[:, None]; at = (ti + i) * nt + b[ok]; w_ = (Gt[pi_].reshape(-1, ns, 3) * ph[:, None]).reshape(-1, ns * 3); H_.index_add_(0, at, w_ * (1 - fr)); H_.index_add_(0, at + 1, w_ * fr)   # shared between the two nearest moments, so drift doesn't make steps
        Z = torch.fft.ifft(torch.fft.fft(H_.reshape(len(tile), nt, ns, 3).permute(2, 0, 3, 1), nt + 2 * n) * G.to(CC))[..., n:n + nt:DEC]; out.append(Z)
    return torch.stack(out, 2)
def lake(seed):  # one lake: echoes with no fish, then with the same fish at four angles
    Q.calibrate(); Q.CAL['louder'] = 1.; YB = 15. if seed % 3 else 10.; g = torch.Generator().manual_seed(seed); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); n, W_ = 90000, 8.; rn = lambda: torch.rand(n, generator=g, dtype=D); t0 = 2 * (YB - 1.75) / c; nt = int(3.9 * 2 / c * FS) // DEC * DEC; e = env()
    X = torch.stack([(rn() - .5) * W_, YB - 5 + 8 * rn(), 4 + .012 * torch.randn(n, generator=g, dtype=D)], 1); A = torch.randn(n, generator=g, dtype=D) * math.sqrt(10 ** -3.8 * W_ * 8 / n); pos = R.path(R.BOAT['slow drift, 1 cm/s'], g); sg = 1. if u(-1, 1) > 0 else -1.; d0, z0 = YB + u(-1., 1.), 4 - u(.15, 1.5)
    kind, L = fish3d.pick(u); L = max(L, .2); hd, ti = u(-pi, pi), math.radians(6) * u(-1, 1); di = torch.randn(3, generator=g, dtype=D); di = di / di.norm(); base = echoes(X, A, pos, t0, nt, e); V = [base]
    for a in AZ: a = math.radians(a) * sg; F = torch.tensor([d0 * math.sin(a), d0 * math.cos(a), z0], dtype=D); b, w = fish3d.make(L, hd, ti, seed, n=7000, view=(-F[0].item(), -F[1].item(), OZ - z0), kind=kind); V.append(base + echoes(torch.stack([F + b + di * .03 * DT * (k - (NP - 1) / 2) for k in range(NP)]), w, pos, t0, nt, e))
    y = torch.stack(V, 1); sc = y.abs().amax().item(); gn = torch.Generator().manual_seed(seed + 77); N = torch.stack([Q.base(Q.noise((12, NP), gn, .75))[..., :nt // 2:DEC // 2].to(CC) for _ in V])   # [variant, channel, ping, band, time]
    return dict(y=torch.view_as_real(y / sc).to(torch.float16).cpu(), sc=sc, N=N, pos=pos + .03e-3 * torch.randn(NP, 4, generator=gn, dtype=D) * torch.tensor([1., 1., 1., 0.], dtype=D), t0=t0, YB=YB, sg=sg, R0=math.hypot(d0, z0 - OZ), flaw=torch.randn(12, 3, 2, generator=gn), L=L, seed=seed)
def points(YB):
    d, a, z = torch.meshgrid(torch.arange(YB - 1.45, YB + 1.45, .025, dtype=D), torch.arange(-12, 12.1, 1.5 if NX <= 20 else 1., dtype=D), torch.tensor([2.6, 3.2, 3.8], dtype=D), indexing='ij'); s = d.shape; d, a, z = (q.reshape(-1) for q in (d, a, z)); r = torch.deg2rad(a); p = torch.stack([d * torch.sin(r), d * torch.cos(r), z], 1); return p, a, (p - torch.tensor([0., OY, OZ], dtype=D)).norm(dim=1), s
BT = torch.linalg.qr(torch.stack([torch.linspace(-1, 1, NP) ** q for q in (0, 1, 2)], 1))[0].to(CC)
def ready(l): p, a, r, s = points(l['YB']); return dict(l, y=l['y'].to(dev), N=l['N'].to(dev), p=p.to(dev), a=a.to(dev), r=r.to(dev), s=s, pos=l['pos'].to(dev), flaw=l['flaw'].to(dev))
def grade(d, l):  # -> loudest mover with no fish, then at the fish for each angle
    E = d[1]; n = len(E); M = torch.zeros(n, NX * NY, device=dev); cen = []
    for i, (x, y, w, h) in enumerate(E): ix = [a * NY + b for a in range(x, x + w) for b in range(y, y + h)]; M[i, ix] = len(ix) ** -.5; cen.append(TILE[ix].mean(0))
    y = l['y'][d[0]]; nv = y.shape[0]; S = torch.einsum('et,vtrc->verc', M, y.reshape(nv, NX * NY, -1, 2).float()).contiguous(); S = torch.view_as_complex(S).reshape(nv, n, NP, 3, -1) * l['sc'] * (3 / len(BANDS)) ** .5; fl = l['flaw'][:n]; S = S * torch.polar(10 ** (2 * fl[..., 0] / 20), math.radians(12) * fl[..., 1])[None, :, None, :, None] + l['N'][:, :n]
    cen = torch.stack(cen).to(dev); p = l['p']; nt = S.shape[-1]; v = torch.zeros(nv, len(p), NP, 3, dtype=CC, device=dev)
    for k in range(NP):
        o = l['pos'][k]; tx = place(torch.zeros(1, 2, dtype=D, device=dev), o)[0]; rx = place(cen, o); tau = ((p - tx).norm(dim=1) + torch.cdist(rx, p)) / c - l['t0']; x = tau * FS / DEC; i = x.floor().long().clamp(1, nt - 3); f = (x - i).float(); C4 = (-f * (f - 1) * (f - 2) / 6, (f + 1) * (f - 1) * (f - 2) / 2, -(f + 1) * f * (f - 2) / 2, (f + 1) * f * (f - 1) / 6)
        for j in range(3):
            q = S[:, :, k, j]; ii = i[None].expand(nv, -1, -1); s = sum(w[None] * q.gather(2, ii + m) for m, w in zip((-1, 0, 1, 2), C4)); v[:, :, k, j] = (s * torch.polar(torch.ones_like(tau), 2 * pi * torch.remainder(F0[j] * tau, 1)).to(CC)[None]).mean(1)
    B = BT.to(dev); st = torch.einsum('kq,vpkj->vpqj', B, v); lo = v - torch.einsum('kq,vpqj->vpkj', B, st); nf = torch.tensor(Q.CAL['nf'], device=dev); sm = lambda m: torch.nn.functional.avg_pool1d(m.reshape(nv, *l['s']).permute(0, 2, 3, 1).reshape(nv, -1, l['s'][0]), 3, 1, 1).reshape(nv, l['s'][1], l['s'][2], l['s'][0]).permute(0, 3, 1, 2)
    mv = sm((lo.abs() ** 2 / nf)[..., BANDS].mean((2, 3))); sl = sm((st[:, :, 0].abs() ** 2 / nf)[..., BANDS].mean(2)); ring = sl.amax((2, 3), keepdim=True); q = (mv / (1 + .02 * ring)).reshape(nv, -1); out = [q[0].max().item()]
    for a, m in zip(AZ, q[1:]): near = ((l['r'] - l['R0']).abs() < .15) & ((l['a'] - a * l['sg']).abs() <= 3); out.append(m[near].max().item())
    return out
def score(G):  # G [lake, 1 + angles]. How far fish stand above what empty water does, as a soft 'found' share
    G = torch.tensor(G).clamp(min=1e-9).log10(); e = G[:, 0]; t = e.mean() + 1.65 * e.std() + .05; return torch.sigmoid((G[:, 1:] - t) / .12).mean().item() * 100
def style(d): x = [e[0] + e[2] / 2 for e in d[1]]; y = [e[1] + e[3] / 2 for e in d[1]]; a, b = max(x) - min(x), max(y) - min(y); return 'row' if b < 1.5 else 'stack' if a < 1.5 else 'block'
SIZE = (2, 3, 4, 6, 8, 12)
def valid(d):
    s = set()
    for x, y, w, h in d[1]:
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > NX or y + h > NY: return False
        for a in range(x, x + w):
            for b in range(y, y + h):
                if (a, b) in s: return False
                s.add((a, b))
    return len(d[1]) in SIZE
norm = lambda d: (d[0], tuple(sorted(d[1])))
def rand(r):
    while True:
        n = r.choice(SIZE); w, h = r.choice((1, 1, 2, 2, 3, 4, 5, 8)), r.choice([q for q in (1, 2, 2, 4, 8) if q <= NY]); d = (r.randrange(3), tuple((r.randint(0, NX - w), r.randint(0, NY - h), w, h) for _ in range(n)))
        if r.random() < .4: y = r.randint(0, NY - h); d = (d[0], tuple((x, y, w, h) for x, _, _, _ in d[1]))
        if valid(d): return norm(d)
def child(r, a, b):
    for _ in range(200):
        s, E = a[0], [list(e) for e in a[1]]
        for _ in range(r.choice((1, 1, 2, 3))):
            t = r.random()
            if t < .3: e = r.choice(E); e[0] += r.choice((-3, -2, -1, 1, 2, 3))
            elif t < .42: e = r.choice(E); e[1] += r.choice((-2, -1, 1, 2))
            elif t < .56: k, v = r.choice((2, 3)), r.choice((1, 2, 3, 4, 5, 8)); [e.__setitem__(k, v) for e in E]
            elif t < .66: k = r.choice((2, 3)); e = r.choice(E); e[k] += r.choice((-1, 1))
            elif t < .74: s = r.randrange(3)
            elif t < .84: E += [[r.randrange(NX), r.randrange(NY), *E[0][2:]] for _ in range(r.choice((1, 2)))]
            elif t < .92 and len(E) > 2: E = r.sample(E, max(2, len(E) - r.choice((1, 2))))
            else: E = r.sample(E, (len(E) + 1) // 2) + [list(e) for e in r.sample(b[1], len(b[1]) // 2)]
        d = (s, tuple(tuple(e) for e in E))
        if valid(d) and norm(d) != a: return norm(d)
    return rand(r)
Y0 = (NY - 2) // 2; X0 = NX // 2 - 6; NAMED = {'our old way: 6 stacked, 45 mm strips': (2, tuple((NX // 2 - 6, i, 11, 1) for i in (0, 1, 3, 4, 6, 7))), '6 in a row, 8 mm squares': (0, tuple((X0 + 2 * i, Y0, 2, 2) for i in range(6))), '12 in a row, 4 mm wide, full height': (0, tuple((X0 + i, 0, 1, NY) for i in range(12))), '6 in a row, spread across the face': (0, tuple((round(i * (NX - 2) / 5), Y0, 2, 2) for i in range(6)))}; NAMED = {k: norm(v) for k, v in NAMED.items() if valid(v)}
def show(d):  # small drawing: . empty, letters are strips
    g = [['.'] * NX for _ in range(NY)]
    for i, (x, y, w, h) in enumerate(d[1]):
        for a in range(x, x + w):
            for b in range(y, y + h): g[b][a] = 'ABCDEFGHIJKL'[i]
    return '\n'.join('      ' + ''.join(q) for q in g if set(q) != {'.'})
if __name__ == '__main__':
    fold, n1, n2, mins = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); os.makedirs(fold, exist_ok=True); os.makedirs('results', exist_ok=True); t0 = time.time(); log = lambda *a: print(f'{(time.time() - t0) / 60:5.1f} min', *a, flush=True); torch.set_grad_enabled(False); Q.calibrate(); Ls = []
    def get(s):
        f = f'{fold}/{s}.pt'
        if not os.path.exists(f): torch.save(lake(s), f + '.tmp'); os.replace(f + '.tmp', f)
        return torch.load(f)
    for i in range(n1):
        Ls.append(get(20000 + i))
        if i in (0, 4, 9, 19, n1 - 1): log(f'{i + 1} of {n1} practice lakes ready')
    r = random.Random(4 + NX); seen = {}; few = min(12, n1); tries = 0
    def run(ds, ids):  # grades a batch on some lakes, one lake at a time on the GPU
        for i in ids:
            l = ready(Ls[i])
            for d in ds:
                if i not in seen.setdefault(d, {}): seen[d][i] = grade(d, l)
    val = lambda d, k: score([seen[d][i] for i in range(k)]); pop = list(NAMED.values()) + [rand(r) for _ in range(140)]; best = {}; rnd = 0; stop = time.time() + mins * 60
    while True:
        pop = [d for d in dict.fromkeys(pop) if d not in seen]; tries += len(pop); run(pop, range(few)); good = sorted(pop, key=lambda d: -val(d, few)); cell = lambda d: (len(d[1]), style(d))
        new = {};
        for d in good: new.setdefault(cell(d), []).append(d)
        go = [d for c_, v in new.items() for d in v[:2] if c_ not in best or val(d, few) > val(best[c_], few) - 2]; run(go, range(n1))
        for d in go:
            if cell(d) not in best or val(d, n1) > val(best[cell(d)], n1): best[cell(d)] = d
        rnd += 1; top = max(best.values(), key=lambda d: val(d, n1)); json.dump([[list(k), d, val(d, n1)] for k, d in best.items()], open('results/design_best.json', 'w'))
        if rnd % 4 == 1: log(f'round {rnd}, {tries} designs tried. Best per channel count:', ' | '.join(f"{n}: {max(v)[0]:.0f} {max(v)[1]}" for n in SIZE if (v := [(val(d, n1), k[1]) for k, d in best.items() if k[0] == n])), '|| by hand:', ' | '.join(f"{k.split(',')[0]} {val(d, few):.0f}" for k, d in NAMED.items()))
        if time.time() > stop: break
        el = list(best.values()); pop = [child(r, r.choice(el), r.choice(el)) for _ in range(70)] + [rand(r) for _ in range(14)]
    fin = dict(NAMED) | {f'search: {k[0]} channels, {k[1]}': d for k, d in best.items()}; Ls.clear(); X = {k: [] for k in fin}; log('exam on new lakes')
    for s in range(n2):
        l = lake(30000 + s); l = ready(l); [X[k].append(grade(d, l)) for k, d in fin.items()]
        if s % 10 == 9: log(s + 1, 'of', n2, 'exam lakes')
    O = {}; print(f'\nFish found on {n2} new lakes at about 5% false alarms, by degrees off center (soft score in front)'); print(' ' * 50, *[f'{a:5.0f}°' for a in AZ])
    for k, g in sorted(X.items(), key=lambda q: -score(q[1])): t = sorted(q[0] for q in g)[int(.95 * n2)]; h = [100 * sum(q[1 + a] > t for q in g) / n2 for a in range(len(AZ))]; O[k] = dict(score=score(g), found=h, design=fin[k], sender=list(SND)[fin[k][0]]); print(f'{score(g):5.0f}  {k:42s}', *[f'{q:5.0f}%' for q in h], f'  sender {list(SND)[fin[k][0]]}')
    for k in sorted(O, key=lambda k: -O[k]['score'])[:6]: print(f"\n   {k}, each letter cell is 4 x 4 mm:\n" + show(fin[k]))
    json.dump(O, open('results/results_design.json', 'w'), indent=1); print('tried', tries, 'designs. DONE')
