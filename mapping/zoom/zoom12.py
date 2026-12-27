"""The spotlight controller on LiveScope's own wiring: one 146 mm strip of 156 pieces, tied into 4 phases (12 receive lines for all three strips). Pitch sets the angle, so the only knob is how each ping spreads its energy over pitch. 0 to 13 degrees below level uses about 560 to 750 kHz.
Same copies of Codex's 13 lakes, same point fish, same three pings of equal energy as zoom.py. A wide ping spreads its energy evenly over its 22.5 degree slice (559 to 1,033 kHz). Pings are added with their best weights, so a spotlight buys loudness against hiss and nothing else.
Hiss is taken from Codex's link budget (300 W, 1.8 ms), then also 15 and 30 dB worse, because real loudness is unproven. No left or right. Not modeled: wiring errors between the 4 phases, fish shape or motion.
Usage: python zoom12.py make <n> <seed> <out> | train <data> <steps> | test <data>"""
import json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from lakes13 import KINDS, sector
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; D, CC = torch.float64, torch.complex64; Zr = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rig.npz')); C, N, PITCH, WIDE = 1480., 156, .146 / 156, .0047; AL = float(Zr['alpha']) / (float(Zr['F']) / 1e6) ** 2; F = torch.arange(540e3, 780e3, 160., dtype=D, device=dev); DF = 160.; HISS = 2 * float(Zr['sigma']) ** 2 / (156 * PITCH * WIDE / (.0007 * .0035))
RS, EL = torch.arange(28., 31.01, .05, dtype=D), torch.arange(1., 13.01, .15, dtype=D); cis = lambda cyc: torch.polar(torch.ones_like(cyc, dtype=torch.float32), (2 * math.pi * torch.remainder(cyc, 1)).float()); weight = lambda ts: .025 * 10 ** ((ts + 35) / 20); pitch_of = lambda el: C / (4 * PITCH * np.sin(np.radians(45. - el)))
def own(f, q): x = f * PITCH * q / C + .25; s = torch.sin(math.pi * x); d = torch.where(s.abs() < 1e-7, torch.ones_like(x), torch.sin(N * math.pi * x) / (N * torch.where(s.abs() < 1e-7, torch.ones_like(s), s))); return d * torch.sinc(f * PITCH * q / C)   # one pass through the strip, wired a quarter wave apart
def strength():  # how tightly each pitch is thrown, in the units of Codex's sender
    fs = torch.linspace(540e3, 780e3, 25, dtype=D, device=dev); q = torch.linspace(-.9999, .9999, 9001, dtype=D, device=dev); x = torch.linspace(-.9999, .9999, 401, dtype=D, device=dev); o = []
    for f in fs: w = 1 - q[:, None] ** 2 - x[None] ** 2; a = torch.where(w > 0, 1 / w.clamp(min=1e-4).sqrt(), torch.zeros_like(w)); o.append((4 * math.pi / ((own(f, q) ** 2)[:, None] * torch.sinc(f * WIDE / C * x)[None] ** 2 * a).sum() / (q[1] - q[0]) / (x[1] - x[0]) / float(Zr['DIlin'])).item())
    return torch.tensor(np.interp(F.cpu().numpy(), fs.cpu().numpy(), o), device=dev)
class Bank:  # once: what each angle and distance should sound like
    def __init__(s): s.G = strength().sqrt(); q = torch.sin(torch.deg2rad(EL.to(dev) - 45)); s.H = (own(F[None], q[:, None]) ** 2 * s.G[None] * 10 ** (-AL * (F[None] / 1e6) ** 2 * 29.5 / 10)).float(); s.R = cis(2 * F[:, None] * (RS.to(dev)[None] - 29.5) / C); s.H2 = s.H ** 2
def water(kind, seed, count, B):  # -> echo strength at every pitch, no hiss
    ch, _ = sector(kind, seed); P = np.concatenate([c[0] for c in ch]); A = np.concatenate([c[1] for c in ch]).astype(complex); g = np.random.default_rng(seed + 555); n = int(g.choice([0, 1, 2], p=[.3, .2, .5])); n = n if count is None else count; r, el, az, ts = g.uniform(28.5, 30.8), g.uniform(4, 8), g.uniform(-6, 6), g.uniform(-58, -42); off = math.degrees(.3556 / (2 * r))
    for e, k in ([(el, 1.)] if n == 1 else [(el - off, 1.), (el + off, 10 ** (-g.uniform(0, 3) / 20))][:n]): e_, a_ = math.radians(e), math.radians(az); P = np.vstack([P, [r * math.cos(e_) * math.sin(a_), r * math.cos(e_) * math.cos(a_), r * math.sin(e_)]]); A = np.append(A, weight(ts) * k * np.exp(1j * g.uniform(0, 6.28)))
    P, A = torch.tensor(P, device=dev), torch.tensor(A, device=dev).to(CC); R = P.norm(dim=1); ok = (P[:, 1] + P[:, 2] > 0) & (P[:, 2] > -.6); P, A, R = P[ok], A[ok], R[ok]; x, q = P[:, 0] / R, (P[:, 2] - P[:, 1]) / math.sqrt(2) / R; Y = torch.zeros(len(F), dtype=CC, device=dev)
    q, x, dr, r_ = q.float(), x.float(), (R - 29.5), R.float(); st = (-2 * DF * dr / C).float()[:, None] * torch.arange(250, device=dev)[None]; st = torch.polar(torch.ones_like(st), 2 * math.pi * torch.remainder(st, 1))   # exact phase once per block, cheap steps inside it
    for k in range(0, len(F), 250): f = F[None, k:k + 250].float(); m = f.shape[1]; Y[k:k + 250] = ((A * cis(-2 * F[k] * dr / C))[:, None] * (own(f, q[:, None]) ** 2 * torch.sinc(f * WIDE / C * x[:, None]) ** 2 * (10 / r_[:, None]) ** 2 * 10 ** (-AL * (f / 1e6) ** 2 * r_[:, None] / 10)) * st[:, :m]).sum(0)
    return Y * B.G.float(), (r, el, az, ts, n, off)
EVEN = 1 / (1033e3 - 559e3)
def lamp(els=None, half=1.):  # energy per hertz of one ping. None = wide. Same total energy
    f = F.float()
    if els is None: return torch.where((f > 559e3) & (f < 1033e3), EVEN, 0.)
    lo, hi = pitch_of(els - half), pitch_of(els + half); e = 4e3; s = ((f - lo + e) / e).clamp(0, 1) * ((hi + e - f) / e).clamp(0, 1); return s / (s.sum() * DF)
def mix(heat):  # the equalizer: spread one ping's energy over angles the way the model's map says
    c = pitch_of(EL.numpy()); w = torch.tensor(np.interp(F.cpu().numpy(), c, heat.double().cpu().numpy() / np.gradient(c), left=0, right=0), device=dev).float(); k = torch.ones(1, 1, 61, device=dev) / 61; w = Fn.conv1d(w[None, None], k, padding=30)[0, 0]; return w / (w.sum() * DF)
def shout(Y, E, hiss, g): return E * Y + E.sqrt() * torch.randn(Y.shape, dtype=CC, generator=g, device=dev) * math.sqrt(hiss / DF)   # one ping, already weighted for adding up
def picture(Z, E, B, hiss):  # Z, E: sums over pings so far -> [3, distance, angle]: loudness over hiss, loudness of the scene itself, and how much light each angle has had
    e = (B.H2 @ E.float().T).T * DF if E.dim() > 1 else B.H2 @ E.float() * DF; ev = (B.H2.sum(1) * EVEN * DF); Z = Z if Z.dim() > 1 else Z[None]; e = e if e.dim() > 1 else e[None]; I = torch.einsum('ef,bf,fr->bre', B.H.to(CC), Z, B.R) * DF; P = I.abs() ** 2 / (hiss * e[:, None].clamp(min=1e-12)); g = (e / ev)[:, None].expand(-1, len(RS), -1); return torch.stack([torch.log10(P + 1) / 2, torch.log10(P / g.clamp(min=1e-3) + .1) / 2, torch.log10(g + .01) / 2], 1)
class Reader(nn.Module):
    def __init__(s, w=48):
        super().__init__(); L = lambda a, b, d: nn.Sequential(nn.Conv2d(a, b, 3, padding=d, dilation=d), nn.GroupNorm(8, b), nn.GELU()); s.a = L(5, w, 1); s.b = nn.ModuleList([L(w, w, d) for d in (1, 2, 4, 8, 2, 1)]); s.o = nn.Conv2d(w, 1, 1); nn.init.constant_(s.o.bias, -4.)
    def forward(s, x, hz): e = torch.linspace(-1, 1, x.shape[-1], device=x.device).expand(len(x), 1, x.shape[2], -1); x = s.a(torch.cat([x, e, (hz / 30.)[:, None, None, None].expand(-1, 1, *x.shape[2:])], 1)); [x := x + b(x) for b in s.b]; return s.o(x)[:, 0]
def loudest(p, taken): m = p.amax(0).clone(); [m.masked_fill_((EL.to(dev) - a).abs() < 1., -9) for a in taken]; return EL[int(m.argmax())].item()
if __name__ == '__main__':
    torch.set_grad_enabled(False); t0 = time.time(); B = Bank(); mode = sys.argv[1]
    if mode == 'make':
        Ys, M = [], []; n, seed = int(sys.argv[2]), int(sys.argv[3])
        for i in range(n):
            y, m = water(KINDS[i % 13], seed + i, None, B); Ys.append(y.cpu()); M.append([*m, i % 13])
            if i % 1000 == 999 or i == 20: print('made', i + 1, f'{time.time() - t0:.0f} s', flush=True)
        torch.save(dict(Y=torch.stack(Ys), M=torch.tensor(M)), sys.argv[4])
    if mode == 'train':
        torch.set_grad_enabled(True); d = torch.load(sys.argv[2]); Y, M = d['Y'].to(dev), d['M']; nv = 520; n = len(Y) - nv; R_, E_ = torch.meshgrid(RS, EL, indexing='ij'); T = torch.stack([(torch.exp(-.5 * ((R_ - m[0]) / .08) ** 2 - .5 * ((E_ - m[1]) / .4) ** 2) * (m[4] > 0)).float() for m in M]).to(dev); torch.manual_seed(0); g = torch.Generator(dev).manual_seed(1); rg = np.random.default_rng(1); net = Reader().to(dev); ST, bs = int(sys.argv[3]), 32; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=ST); even = lamp(); best = 9; tot = []
        ls = lambda o, t: (Fn.binary_cross_entropy_with_logits(o, t, reduction='none') * (1 + 30 * t)).mean()
        def batch(ix, rg):  # random histories: one wide, three wide, or wide plus one or two spotlights aimed anywhere
            hz = torch.tensor(rg.choice([0., 15., 30.], len(ix)), device=dev).float(); h = HISS * 10 ** (hz / 10); Es = []
            for q in ix: k = rg.integers(0, 5); E = [even] if k == 0 else [even] * 3 if k == 1 else [even] + [lamp(float(M[q, 1] + rg.normal(0, .7)) if rg.random() < .35 else float(rg.uniform(1.5, 11.5)), float(rg.choice([.6, 1., 2.]))) for _ in range(1 if k == 2 else 2)]; Es.append(sum(E))
            E = torch.stack(Es); Z = E * Y[ix] + E.sqrt() * torch.randn(E.shape, dtype=CC, generator=g, device=dev) * (h[:, None] / DF).sqrt(); x = torch.cat([picture(Z[j], E[j], B, h[j]) for j in range(len(ix))]); return x, hz, T[ix]
        for s in range(ST):
            with torch.no_grad(): x, hz, t = batch(rg.integers(0, n, bs), rg)
            l = ls(net(x, hz), t); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot.append(l.item())
            if s % 500 == 499:
                with torch.no_grad(): r2 = np.random.default_rng(7); v = np.mean([ls(net(*(b := batch(np.arange(q, q + 40), r2))[:2]), b[2]).item() for q in range(n, len(Y), 40)])
                print(f'step {s + 1}: {np.mean(tot[-500:]):.4f} | unseen {v:.4f}  {time.time() - t0:.0f} s', flush=True)
                if v < best: best = v; torch.save(net.state_dict(), 'reader12.pt')
    if mode == 'test':
        d = torch.load(sys.argv[2]); Y, M = d['Y'].to(dev), d['M']; net = Reader().to(dev); net.load_state_dict(torch.load('reader12.pt')); net.eval(); even = lamp(); ARMS = ('three wide', 'random', 'loudest', 'model', 'equalizer', 'told'); res = {}; loud = []
        for hz in (0., 15., 30.):
            h = HISS * 10 ** (hz / 10); hzt = torch.tensor([hz], device=dev).float(); see = lambda Z, E: (x := picture(Z, E, B, h), net(x, hzt)[0])
            for i in range(len(Y)):
                r, el, az, ts, c, off, kn = M[i].tolist(); rg = np.random.default_rng(i)
                for a in ARMS:
                    g = torch.Generator(dev).manual_seed(10 * i + 3); E = even.clone(); Z = shout(Y[i], even, h, g); p, m = see(Z, E); aims = []
                    if a == 'three wide' and i < 400 and c: loud.append((hz, ts, (p[0, 0][(RS.to(dev) - r).abs() < .1][:, (EL.to(dev) - el).abs() < .5].max() * 20).item()))
                    for k in range(2):
                        if a == 'three wide': e = even
                        elif a == 'equalizer': q = torch.sigmoid(m).amax(0); e = .85 * mix(q + 1e-6) + .15 * even * (F.float() < pitch_of(13.)) / (even * (F.float() < pitch_of(13.))).sum() / DF
                        else:
                            if a == 'random': t = float(rg.uniform(1.5, 11.5))
                            elif a == 'loudest': t = loudest(p[0, 1], aims)
                            elif a == 'told': t = el
                            else: q = torch.sigmoid(m).amax(0); q = torch.where((EL.to(dev) - aims[0]).abs() < 1., q * .5, q) if aims else q; t = EL[int(q.argmax())].item()
                            aims.append(t); e = lamp(t)
                        Z = Z + shout(Y[i], e, h, g); E = E + e
                        if a in ('model', 'equalizer') or k == 1: p, m = see(Z, E)
                    k = int(m.argmax()); res.setdefault((hz, a), []).append((int(c), ts, m.max().item(), abs(RS[k // len(EL)].item() - r) < .2 and abs(EL[k % len(EL)].item() - el) < .75, KINDS[int(kn)], min([abs(t - el) for t in aims], default=99) < 1., i))
            print('tested', hz, f'{time.time() - t0:.0f} s', flush=True)
        O = {}; print(f'\n{len(Y)} new lakes on 12 wires. Found at 5% false alarms'); m45 = {hz: np.median([s - (ts + 45) for q, ts, s in loud if q == hz]) for hz in (0., 15., 30.)}
        for hz in (0., 15., 30.):
            print(f'\n== hiss {hz:.0f} dB worse than the budget (a -45 dB fish stands about {m45[hz]:.0f} dB over hiss after one wide ping)\n{"":12s} found | faint (under -50 dB) | on the fish | timber | bait'); hits = {}
            for a in ARMS: v = res[hz, a]; cut = sorted(q[2] for q in v if not q[0]); cut = cut[int(.95 * len(cut))]; P = [q for q in v if q[0]]; f = lambda S: 100 * sum(q[3] and q[2] > cut for q in S) / max(1, len(S)); hits[a] = {q[6]: q[3] and q[2] > cut for q in P}; O[f'{hz:.0f} | {a}'] = dict(found=f(P), faint=f([q for q in P if q[1] < -50]), lit=100 * sum(q[5] for q in P) / len(P), kinds={k: f([q for q in P if q[4] == k]) for k in KINDS}); o = O[f'{hz:.0f} | {a}']; print(f'{a:12s} {o["found"]:4.0f}% | {o["faint"]:4.0f}% | {o["lit"]:4.0f}% | {o["kinds"]["timber"]:4.0f}% | {o["kinds"]["bait"]:4.0f}%')
            for a in ('model', 'equalizer'): x = sum(hits[a][i] and not hits['three wide'][i] for i in hits[a]); y = sum(hits['three wide'][i] and not hits[a][i] for i in hits[a]); print(f'   {a} alone found {x}, three wide alone found {y}')
        json.dump(O, open('results/results_zoom12.json', 'w'), indent=1); print('DONE')
