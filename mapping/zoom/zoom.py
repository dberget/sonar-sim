"""Software-controlled aperture: a wide look, then spotlights aimed by software, in copies of Codex's 13 random lakes about 100 ft out (lakes13.py). Receivers: Codex's 256-piece sunflower, 180 x 32 mm. Sender: its 124 mm line of 156 pieces, 300 W, 1.04 MHz.
Every arm gets three pings of equal energy: three wide; wide + two spotlights at the loudest spots; at random; where the model says; or told where the fish is (the ceiling). One small network reads the picture for every arm, and its map is also what aims the model's spotlights.
Fish are Codex's test targets: none, one, or two points 14 inches apart, -42 to -58 dB. Not modeled: fish shape or motion, head rotation, 12-bit recorder. Usage: python zoom.py make <n> <seed> <out> | train <data> <passes> | test <per kind>"""
import json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from lakes13 import KINDS, sector
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; CC = torch.complex64; D = torch.float64; Z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rig.npz')); C, F, AL, SIG, FS = 1480., float(Z['F']), float(Z['alpha']), 70e-6, 59200.; RX = torch.tensor(Z['rx'], device=dev); U = torch.tensor(Z['U'], device=dev); DRIVE = torch.tensor(Z['drive'], device=dev).to(CC); NOISE = float(Z['sigma']); T0, NT = 2 * 27.3 / C, 352
RS, EL, AZ = torch.arange(28., 31.01, .05, dtype=D), torch.arange(1., 13.01, .15, dtype=D), torch.arange(-9., 9.01, 1.5, dtype=D); rad = torch.deg2rad; cis = lambda cyc: torch.polar(torch.ones_like(cyc, dtype=torch.float32), (2 * math.pi * torch.remainder(cyc, 1)).float())
weight = lambda ts: .025 * 10 ** ((ts + 35) / 20); ball = lambda r, e, a: torch.stack([r * torch.cos(e) * torch.sin(a), r * torch.cos(e) * torch.cos(a), r * torch.sin(e)], -1)
def lamp(el=None):  # sender's drive: None = Codex's wide fan, else a spotlight focused 29.5 m out at that angle below level. Same total power
    if el is None: return DRIVE / math.sqrt(156)
    e = math.radians(el); p = torch.tensor([29.5 * math.cos(e), 29.5 * math.sin(e)], dtype=D, device=dev); w = torch.hann_window(158, periodic=False, device=dev)[1:-1]; d = ((p[0] + U / math.sqrt(2)) ** 2 + (p[1] - U / math.sqrt(2)) ** 2).sqrt(); return cis(F / C * (d - 29.5)) * w / w.pow(2).sum().sqrt()
class Water:  # one lake with its fish: receive paths worked out once, then any ping is cheap
    def __init__(s, kind, seed, count=None):
        ch, _ = sector(kind, seed); P = torch.tensor(np.concatenate([c[0] for c in ch]), dtype=D); A = torch.tensor(np.concatenate([c[1] for c in ch]), dtype=torch.float32).to(CC); g = np.random.default_rng(seed + 555); s.count = int(g.choice([0, 1, 2], p=[.3, .2, .5])) if count is None else count; s.r, s.el, s.az, s.ts = g.uniform(28.5, 30.8), g.uniform(4, 8), g.uniform(-6, 6), g.uniform(-58, -42); off = math.degrees(.3556 / (2 * s.r)); s.off = off; T = [(s.el, 1.)] if s.count == 1 else [(s.el - off, 1.), (s.el + off, 10 ** (-g.uniform(0, 3) / 20))][:s.count]
        for e, k in T: P = torch.cat([P, ball(torch.tensor(s.r, dtype=D), torch.tensor(math.radians(e), dtype=D), torch.tensor(math.radians(s.az), dtype=D))[None]]); A = torch.cat([A, torch.polar(torch.tensor([weight(s.ts) * k], dtype=torch.float32), torch.tensor([float(g.uniform(0, 6.28))]))])
        P, A = P.to(dev), A.to(dev); r = P.norm(dim=1); ok = (P[:, 1] + P[:, 2] > 0) & (P[:, 2] > -.6); P, A, r = P[ok], A[ok], r[ok]; s.P, s.rr = P, r; x, q = P[:, 0] / r, (P[:, 2] - P[:, 1]) / math.sqrt(2) / r; pat = (torch.sinc(.0007 * F / C * q) * torch.sinc(.0035 * F / C * x)) ** 2; s.A = A * (pat * (10 / r) ** 2 * 10 ** (-AL * r / 10)).float()
        lr = torch.cdist(P, RX); tau = (r[:, None] + lr) / C; b = (tau - T0) * FS; i = b.floor().long(); good = (i >= 0) & (i < NT - 1); fr = (b - i).float(); s.ph = cis(-F * tau) * (r[:, None] / lr).float() * good; s.ix = (i.clamp(0, NT - 2) + torch.arange(len(RX), device=dev)[None] * NT); s.fr = fr; f = torch.fft.fftfreq(NT, 1 / FS, device=dev, dtype=D); h = torch.exp(-.5 * (f * 2 * math.pi * SIG) ** 2); s.h = (h / torch.exp(-.5 * (torch.fft.fftfreq(4096, 1 / FS, dtype=D) * 2 * math.pi * SIG) ** 2).mean()).to(CC); s.g = torch.Generator(dev).manual_seed(seed); c = torch.randn(len(RX), 2, generator=s.g, device=dev); s.cal = torch.polar(10 ** (.1 * c[:, 0] / 20), math.radians(.8) * c[:, 1])[:, None]
    def clean(s, drive):  # what 256 receivers hear, no noise
        t = torch.stack([s.P[:, 1], s.P[:, 2]], 1); out = torch.zeros(len(s.P), dtype=CC, device=dev)
        for k in range(0, len(U), 52): u = U[k:k + 52]; d = (s.P[:, :1] ** 2 + (t[:, :1] + u[None] / math.sqrt(2)) ** 2 + (t[:, 1:] - u[None] / math.sqrt(2)) ** 2).sqrt(); out += cis(-F / C * (d - s.rr[:, None])) @ drive[k:k + 52]
        v = (s.A * out)[:, None] * s.ph; Y = torch.zeros(len(RX) * NT, dtype=CC, device=dev); Y.index_add_(0, s.ix.reshape(-1), (v * (1 - s.fr)).reshape(-1)); Y.index_add_(0, s.ix.reshape(-1) + 1, (v * s.fr).reshape(-1)); return torch.fft.ifft(torch.fft.fft(Y.reshape(len(RX), NT)) * s.h) * s.cal
    def hear(s, drive, pings=1): Y = s.clean(drive); return Y + torch.randn(Y.shape, dtype=CC, generator=s.g, device=dev) * NOISE * math.sqrt(2) / math.sqrt(pings)
def look(Y, rs, el, az):  # software focusing at any spots -> power [distance, angle, side]
    R, E, A = torch.meshgrid(rs, el, az, indexing='ij'); sh = R.shape; q = ball(R.reshape(-1), rad(E.reshape(-1)), rad(A.reshape(-1))).to(dev); R = R.reshape(-1).to(dev); out = torch.zeros(len(q), device=dev); n = torch.arange(len(RX), device=dev)[None] * NT; y = Y.reshape(-1)
    for c in range(0, len(q), 24000): tau = (R[c:c + 24000, None] + torch.cdist(q[c:c + 24000], RX)) / C; b = (tau - T0) * FS; i = b.floor().long().clamp(0, NT - 2); fr = (b - i).float(); out[c:c + 24000] = ((y[i + n] * (1 - fr) + y[i + n + 1] * fr) * cis(F * tau)).mean(1).abs() ** 2
    return out.reshape(sh)
FLOOR = None
def floor():  # what plain hiss looks like after focusing
    global FLOOR
    if FLOOR is None: FLOOR = 2 * NOISE ** 2 / len(RX)
    return FLOOR
pic = lambda Y: (torch.log10(look(Y, RS, EL, AZ) / floor() + 1.) / 2.).permute(2, 0, 1)   # [side, distance, angle]
def aims_map(aims): m = torch.zeros(len(EL), device=dev); [m.copy_(torch.maximum(m, torch.exp(-.5 * ((EL.to(dev).float() - a) / .5) ** 2))) for a in aims]; return m[None, None].expand(1, len(RS), -1)
def stack(wide, zooms, aims, n):  # fixed-size input: wide picture, strongest spotlight picture, where they pointed, how many wide pings
    z = torch.stack(zooms).amax(0) if zooms else torch.zeros_like(wide); return torch.cat([wide, z, aims_map(aims), torch.full((1, len(RS), len(EL)), n / 3, device=dev)])
class Reader(nn.Module):
    def __init__(s, c=2 * len(AZ) + 2, w=48):
        super().__init__(); B = lambda a, b, d: nn.Sequential(nn.Conv2d(a, b, 3, padding=d, dilation=d), nn.GroupNorm(8, b), nn.GELU()); s.a = B(c + 1, w, 1); s.b = nn.ModuleList([B(w, w, d) for d in (1, 2, 4, 8, 2, 1)]); s.o = nn.Conv2d(w, 1, 1); nn.init.constant_(s.o.bias, -4.)
    def forward(s, x): e = torch.linspace(-1, 1, x.shape[-1], device=x.device).expand(len(x), 1, x.shape[2], -1); x = s.a(torch.cat([x, e], 1)); [x := x + b(x) for b in s.b]; return s.o(x)[:, 0]
def truth(r, el, count): R, E = torch.meshgrid(RS, EL, indexing='ij'); return (torch.exp(-.5 * ((R - r) / .08) ** 2 - .5 * ((E - el) / .4) ** 2) * (count > 0)).float()
def brightest(p, taken):  # the simple rule: loudest angle not already lit
    m = p.amax((0, 1)).clone()
    for a in taken: m[(EL.to(dev) - a).abs() < 1.] = -1
    return EL[int(m.argmax())].item()
def two(Y, w):  # do two fish SHOW as two? Look along the angle through the fish, best side and distance: two peaks, 3 dB dip, spaced right
    if w.count < 2: return False
    e = torch.arange(w.el - 1.1, w.el + 1.1, .02, dtype=D); P = look(Y, torch.tensor([w.r - .03, w.r, w.r + .03], dtype=D), e, torch.tensor([w.az - 1, w.az, w.az + 1], dtype=D)).permute(0, 2, 1).reshape(9, -1); p = P[P.amax(1).argmax()].cpu().numpy(); k = [i for i in range(1, len(p) - 1) if p[i] > p[i - 1] and p[i] > p[i + 1]]; k = sorted(k, key=lambda i: -p[i])[:2]
    if len(k) < 2: return False
    i, j = sorted(k); return bool(min(p[i], p[j]) >= 2 * p[i:j + 1].min() and abs((j - i) * .02 - 2 * w.off) < .25 * 2 * w.off and abs((i + j) * .01 + e[0].item() - w.el) < .3 and min(p[i], p[j]) > .1 * max(p[i], p[j]))
if __name__ == '__main__':
    torch.set_grad_enabled(False); t0 = time.time(); mode = sys.argv[1]
    if mode == 'make':
        n, seed, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; X, M = [], []
        for i in range(n):
            w = Water(KINDS[i % 13], seed + i); g = np.random.default_rng(seed + i + 9); wide = pic(w.hear(lamp())); a = [float(g.uniform(2, 11)) if g.random() < .45 else (w.el + float(g.normal(0, .5)) if g.random() < .7 else brightest(wide, [])) for _ in range(2)]; z = [pic(w.hear(lamp(q))) for q in a]; w3 = pic(w.hear(lamp(), 3)); X.append(torch.stack([wide, w3, *z]).half().cpu()); M.append([w.r, w.el, w.az, w.ts, w.count, i % 13, *a])
            if i % 200 == 199 or i == 4: print(i + 1, 'of', n, f'{time.time() - t0:.0f} s', flush=True)
        torch.save(dict(X=torch.stack(X), M=torch.tensor(M)), out)
    if mode == 'train':
        torch.set_grad_enabled(True); d = torch.load(sys.argv[2]); X, M = d['X'], d['M']; nv = 260; n = len(X) - nv; T = torch.stack([truth(m[0], m[1], m[4]) for m in M]); torch.manual_seed(0); net = Reader().to(dev); EP = int(sys.argv[3]); bs = 24; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EP * (n // bs)); am = torch.exp(-.5 * ((EL.float()[None, None] - M[:, 6:8, None]) / .5) ** 2)
        def batch(ix, how):  # how: 0 one wide, 1 three wide, 2 wide + one spotlight, 3 wide + two
            x = X[ix].to(dev).float(); h = how.to(dev)[:, None, None, None]; wide = torch.where(h == 1, x[:, 1], x[:, 0]); z = torch.where(h == 2, x[:, 2], torch.where(h == 3, torch.maximum(x[:, 2], x[:, 3]), torch.zeros_like(wide))); a = am[ix].to(dev)[:, :, None, None].expand(-1, -1, -1, len(RS), -1); a = torch.where(h == 2, a[:, 0], torch.where(h == 3, a.amax(1), torch.zeros_like(a[:, 0]))); return torch.cat([wide, z, a, torch.where(h == 1, 1., 1 / 3).expand(-1, 1, len(RS), len(EL))], 1)
        ls = lambda o, t: (Fn.binary_cross_entropy_with_logits(o, t, reduction='none') * (1 + 30 * t)).mean(); best = 9
        for e in range(EP):
            net.train(); p = torch.randperm(n); tot = 0
            for k in range(0, n - bs + 1, bs): ix = p[k:k + bs]; x = batch(ix, torch.randint(0, 4, (bs,))); t = T[ix].to(dev); (x, t) = (x.flip(2), t.flip(1)) if torch.rand(1) < .5 else (x, t); l = ls(net(x), t); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot += l.item()
            if e % 4 == 3 or e == EP - 1:
                net.eval(); v = []
                with torch.no_grad():
                    for how in range(4): v.append(np.mean([ls(net(batch(torch.arange(q, min(q + 26, len(X))), torch.full((min(26, len(X) - q),), how))), T[q:q + 26].to(dev)).item() for q in range(n, len(X), 26)]))
                print(f'pass {e + 1}: {tot / (n // bs):.4f} | unseen: one wide {v[0]:.4f}, three wide {v[1]:.4f}, + one spotlight {v[2]:.4f}, + two {v[3]:.4f}  {time.time() - t0:.0f} s', flush=True)
                if sum(v) < best: best = sum(v); torch.save(net.state_dict(), 'reader.pt')
    if mode == 'test':
        net = Reader().to(dev); net.load_state_dict(torch.load('reader.pt')); net.eval(); ask = lambda *a: net(stack(*a)[None])[0]; N = int(sys.argv[2]); log = 'results/zoom_rows.jsonl'; os.makedirs('results', exist_ok=True); rows = [json.loads(q) for q in open(log)] if os.path.exists(log) else []; had = {(r['kind'], r['seed']) for r in rows}; keep = open(log, 'a')
        for i in range(N):
            for kn, kind in enumerate(KINDS):
                seed = 900000 + 100 * i + kn
                if (kind, seed) in had: continue
                w = Water(kind, seed, (0, 2, 2, 1, 2)[i % 5]); g = np.random.default_rng(seed + 9); Yw = w.hear(lamp()); wide = pic(Yw); Y3 = w.hear(lamp(), 3); arms = {'three wide': ([], lambda a, m: None)}; R = {}
                def grade(m, aims, Ys): k = int(m.argmax()); r, e = RS[k // len(EL)].item(), EL[k % len(EL)].item(); return dict(score=m.max().item(), near=abs(r - w.r) < .2 and abs(e - w.el) < .75, at=m[(RS.to(dev) - w.r).abs() < .2][:, (EL.to(dev) - w.el).abs() < .75].max().item(), two=any(two(y, w) for y in Ys), aims=aims, lit=min([abs(a - w.el) for a in aims], default=99.) < .6)
                R['three wide'] = grade(ask(pic(Y3), [], [], 3), [], [Y3]); first = ask(wide, [], [], 1); R['one wide only'] = grade(first, [], [Yw])
                for arm in ('loudest', 'random', 'model', 'told'):
                    aims, zs, Ys = [], [], []
                    for q in range(2):
                        if arm == 'loudest': a = brightest(wide, aims)
                        elif arm == 'random': a = float(g.uniform(2, 11))
                        elif arm == 'told': a = w.el + (0 if q == 0 else 2.5)
                        else:
                            m = torch.sigmoid(first if q == 0 else ask(wide, zs, aims, 1)).amax(0)
                            if q: lit = (EL.to(dev) - aims[0]).abs() < .6; m = torch.where(lit, m * .5, m)
                            a = EL[int(m.argmax())].item()
                        Y = w.hear(lamp(a)); aims.append(a); zs.append(pic(Y)); Ys.append(Y)
                    R[arm] = grade(ask(wide, zs, aims, 1), aims, Ys)
                row = dict(kind=kind, seed=seed, count=w.count, ts=w.ts, el=w.el, arms=R); rows.append(row); keep.write(json.dumps(row) + '\n'); keep.flush()
            if i in (0, 1) or i % 5 == 4: print(i + 1, 'of', N, 'rounds', f'{time.time() - t0:.0f} s', flush=True)
        E, P1 = [r for r in rows if r['count'] == 0], [r for r in rows if r['count']]; P2 = [r for r in rows if r['count'] == 2]; pc = lambda v: 100 * sum(v) / max(1, len(v)); O = {}; print(f'\n{len(rows)} new lakes ({len(E)} with no fish). Found = reader\'s top spot is the fish, at 5% false alarms. Shows as two = two peaks on the picture, 3 dB dip\n{"":16s} found | faint (under -50 dB) | shows as two | faint | spotlight on the fish')
        for a in ('one wide only', 'three wide', 'random', 'loudest', 'model', 'told'): cut = sorted(r['arms'][a]['score'] for r in E)[int(.95 * len(E))]; hit = lambda r: r['arms'][a]['near'] and r['arms'][a]['score'] > cut; f = lambda S: pc([hit(r) for r in S]); s = lambda S: pc([r['arms'][a]['two'] for r in S]); dim = lambda S: [r for r in S if r['ts'] < -50]; O[a] = dict(found=f(P1), faint=f(dim(P1)), two=s(P2), two_faint=s(dim(P2)), lit=pc([r['arms'][a]['lit'] for r in P1]), kinds={k: (f([r for r in P1 if r['kind'] == k]), s([r for r in P2 if r['kind'] == k])) for k in KINDS}); print(f'{a:16s} {O[a]["found"]:4.0f}% | {O[a]["faint"]:4.0f}% | {O[a]["two"]:4.0f}% | {O[a]["two_faint"]:4.0f}% | {O[a]["lit"]:4.0f}%')
        print('\nBy lake, found / shows as two:'); [print(f'{k:9s}', ' | '.join(f"{a} {O[a]['kinds'][k][0]:3.0f}/{O[a]['kinds'][k][1]:3.0f}" for a in ('three wide', 'loudest', 'model', 'told'))) for k in KINDS]; json.dump(O, open('results/results_zoom.json', 'w'), indent=1); print('DONE')
