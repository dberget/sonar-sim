"""Any pitch-steered layout from the LiveScope agent's piece tables, in the copies of Codex's 13 lakes, judged by its own freshly trained reader. Only the forward strip matters here (fish 4 to 8 degrees below level, 100 ft out).
Every piece is placed where the table says; every receive line is recorded by itself with its own hiss and combined the best way for each spot (matched filter). Sends through all of the strip's lines; a layout with side-by-side columns sends them slightly defocused so it still lights the 20 degree side view.
Three wide pings, hiss at the budget, 15 and 30 dB worse. Also: how far off left or right is the fish placed? Opposite pieces (0 and 180 degrees) may share a line, one side's polarity flipped. Usage: python designs.py <pieces.json> <practice lakes> <test lakes> <steps>"""
import json, math, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import zoom12 as Z
from lakes13 import KINDS, sector
dev, D, CC, F, DF, C = Z.dev, Z.D, Z.CC, Z.F, Z.DF, Z.C; RS, EL, cis = Z.RS, Z.EL, Z.cis; TAU = 2 * math.pi
class Rig:
    def __init__(s, path):
        d = json.load(open(path)); P = [p for p in d['pieces' if 'pieces' in d else 'elements'] if p['facing_tilt_deg'] > 10]; s.name, s.lines = d['name'], d['lines']; a = math.radians(22.5); u = np.array([p['y'] * math.cos(a) - p['z'] * math.sin(a) for p in P]) / 1e3; u -= u.mean(); x = np.array([p['x'] for p in P]) / 1e3; x -= x.mean(); [p.update(line=p['listen_line']) for p in P if 'listen_line' in p]; L = sorted({p['line'] for p in P}); s.n = len(L); s.w, s.h = P[0]['width'] / 1e3, P[0]['height'] / 1e3; ln = np.array([L.index(p['line']) for p in P]); s.x = torch.tensor([x[ln == k].mean() for k in range(s.n)], device=dev); assert max(np.ptp(x[ln == k]) for k in range(s.n)) < 1e-4; s.ph = np.array([np.radians(P[int(np.argmax(ln == k))]['phase_deg']) for k in range(s.n)]); pl = np.cos(np.radians([p['phase_deg'] for p in P]) - s.ph[ln]); assert np.allclose(abs(pl), 1); s.cnt = torch.tensor([(ln == k).sum() for k in range(s.n)], device=dev) / len(P)
        s.ds = .004; s.s0 = -560.; sv = torch.arange(s.s0, 560., s.ds, dtype=D); s.lut = torch.stack([(torch.polar(torch.ones(1, dtype=D), TAU * sv[:, None] * torch.tensor(u[ln == k])[None]) * torch.tensor(pl[ln == k])[None]).sum(1) / len(P) for k in range(s.n)]).to(CC).to(dev); s.hiss = Z.HISS * 156 * Z.PITCH * Z.WIDE / (len(P) * s.w * s.h); cols = len({round(float(v) * 1e5) for v in s.x}); s.side = cols > 1; s.AZ = torch.arange(-9., 9.01, 3., dtype=D) if s.side else torch.zeros(1, dtype=D)
        best = None; e, z = torch.deg2rad(torch.tensor([6.], dtype=D)), torch.deg2rad(torch.arange(-8., 8.1, 2., dtype=D)); f0 = torch.tensor([float(Z.pitch_of(6.))], dtype=D, device=dev)
        for sg in (1, -1):
            for b in ((0., .15, .3, .45, .6, .8, 1.) if s.side else (0.,)):
                xm = s.x.abs().max().clamp(min=1e-6); s.tx = torch.polar(torch.ones(s.n, dtype=D, device=dev), torch.tensor(sg * s.ph, device=dev) + TAU * b * (s.x / xm) ** 2).to(CC); v = [(s.ears(f0, *s.dirs(e, q[None])) * s.tx[:, None, None]).sum(0).abs().item() for q in z]; m = min(v)
                if best is None or m > best[0]: best = (m, s.tx, b, v)
        s.tx = best[1]; print(s.name, '|', s.lines, 'lines,', s.n, 'on the forward strip,', cols, 'columns | sent strength across -8 to 8 deg:', [round(q, 2) for q in best[3]], 'defocus', best[2]); s.G = s.throw(); E_, A_ = torch.meshgrid(torch.deg2rad(EL), torch.deg2rad(s.AZ), indexing='ij'); s.B = s.bank(E_.reshape(-1), A_.reshape(-1)); s.R = cis(2 * F[:, None] * (RS.to(dev)[None] - 29.5) / C); s.e0 = ((s.B.abs() ** 2) / s.cnt[None, :, None]).sum((1, 2)) * DF * Z.EVEN
    def dirs(s, e, a): return (-(torch.sin(e) - torch.cos(e) * torch.cos(a)) / math.sqrt(2)).to(dev), (torch.cos(e) * torch.sin(a)).to(dev)   # along the strip (toward the bow), and to the side
    def ears(s, f, q, sx):  # what each line hears from a direction, per unit wave: [line, direction, pitch]
        f, q, sx = f.float(), q.float(), sx.float(); i = ((f[None] * q[:, None] / C - s.s0) / s.ds).round().int().clamp(0, s.lut.shape[1] - 1); own = torch.sinc(f[None] * s.h / C * q[:, None]) * torch.sinc(f[None] * s.w / C * sx[:, None]); sh = f[None] * sx[:, None] / C; cols = {}; out = []   # table is fine enough to just take the nearest entry
        for k in range(s.n):
            c = round(float(s.x[k]) * 1e6)
            if c not in cols: cols[c] = own * torch.polar(torch.ones_like(sh), TAU * s.x[k].float() * sh) if s.side else own
            out.append(s.lut[k][i] * cols[c])
        return torch.stack(out)
    def throw(s):  # same total watts for every layout: how tightly each pitch is thrown
        q = torch.linspace(-.9999, .9999, 6001, dtype=D, device=dev); x = torch.linspace(-.9999, .9999, 241, dtype=D, device=dev); o = []; fs = torch.linspace(540e3, 780e3, 13, dtype=D, device=dev)
        for f in fs:
            tot = 0.
            for xx in x: w = 1 - q ** 2 - xx ** 2; ok = w > 0; tot += float((((s.ears(f[None], q[ok], torch.full_like(q[ok], xx)) * s.tx[:, None, None]).sum(0).abs()[:, 0] ** 2) / w[ok].clamp(min=1e-4).sqrt()).sum())
            o.append(4 * math.pi / (tot * float((q[1] - q[0]) * (x[1] - x[0]))) / float(Z.Zr['DIlin']))
        return torch.tensor(np.interp(F.cpu().numpy(), fs.cpu().numpy(), o), device=dev).sqrt().float()
    def bank(s, e, a): q, sx = s.dirs(e, a); h = s.ears(F, q, sx); t = (h * s.tx[:, None, None]).sum(0); return (h * t[None]).permute(1, 0, 2) * (s.G * 10 ** (-Z.AL * (F / 1e6) ** 2 * 29.5 / 10).float())   # [spot, line, pitch]
    def lake(s, kind, seed):
        ch, _ = sector(kind, seed); P = np.concatenate([c[0] for c in ch]); A = np.concatenate([c[1] for c in ch]).astype(complex); g = np.random.default_rng(seed + 555); n = int(g.choice([0, 1, 2], p=[.3, .2, .5])); r, el, az, ts = g.uniform(28.5, 30.8), g.uniform(4, 8), g.uniform(-6, 6), g.uniform(-58, -42); off = math.degrees(.3556 / (2 * r))
        for e, k in ([(el, 1.)] if n == 1 else [(el - off, 1.), (el + off, 10 ** (-g.uniform(0, 3) / 20))][:n]): e_, a_ = math.radians(e), math.radians(az); P = np.vstack([P, [r * math.cos(e_) * math.sin(a_), r * math.cos(e_) * math.cos(a_), r * math.sin(e_)]]); A = np.append(A, Z.weight(ts) * k * np.exp(1j * g.uniform(0, 6.28)))
        P, A = torch.tensor(P, device=dev), torch.tensor(A, device=dev).to(CC); R = P.norm(dim=1); ok = (P[:, 1] + P[:, 2] > 0) & (P[:, 2] > -.6); P, A, R = P[ok], A[ok], R[ok]; sx, q = P[:, 0] / R, (P[:, 1] - P[:, 2]) / math.sqrt(2) / R; dr, r_ = R - 29.5, R.float(); Y = torch.zeros(s.n, len(F), dtype=CC, device=dev); st = (-2 * DF * dr / C).float()[:, None] * torch.arange(250, device=dev)[None]; st = torch.polar(torch.ones_like(st), TAU * torch.remainder(st, 1))
        for k in range(0, len(F), 250): f = F[k:k + 250]; h = s.ears(f, q, sx); t = (h * s.tx[:, None, None]).sum(0); w = (A * cis(-2 * F[k] * dr / C))[:, None] * ((10 / r_[:, None]) ** 2 * 10 ** (-Z.AL * (f[None].float() / 1e6) ** 2 * r_[:, None] / 10)) * st[:, :len(f)] * t; Y[:, k:k + 250] = torch.einsum('lpf,pf->lf', h, w)
        return Y * s.G, (r, el, az, ts, n, off)
    def seen(s, Y, hz, pings, g):  # three pings added up, hiss and all -> matched filter output per line, ready to focus
        h = s.hiss * 10 ** (hz / 10); return (Y + torch.randn(Y.shape, dtype=CC, generator=g, device=dev) * (h[:, None, None] * s.cnt[None, :, None] / (pings * Z.EVEN * DF)).sqrt().float()) / s.cnt[None, :, None].float(), h / pings
    def focus(s, V, B, R): return torch.einsum('elf,blf,fr->bre', B.conj(), V, R).abs() ** 2   # best weights: quieter lines count more
    def picture(s, Y, hz, pings, g):
        V, h = s.seen(Y, hz, pings, g); P = s.focus(V, s.B, s.R) * (DF * Z.EVEN) ** 2 / (h[:, None, None] * s.e0[None, None]).float(); P = P.reshape(len(Y), len(RS), len(EL), len(s.AZ)); m, i = P.max(-1); m = m.float(); return torch.stack([torch.log10(m + 1) / 2, torch.log10(m * 10 ** (hz[:, None, None].float() / 10) + .1) / 2, (s.AZ.to(dev)[i] / 9).float()], 1), V
if __name__ == '__main__':
    path, n, nt, ST = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); torch.set_grad_enabled(False); s = Rig(path); say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True); say('ready'); Ys, M = torch.zeros(n + nt, s.n, len(F), dtype=CC), []
    for i in range(n + nt):
        y, m = s.lake(KINDS[i % 13], (200000 if i < n else 950000) + i % max(n, 1) if i < n else 950000 + i - n); Ys[i] = y.cpu(); M.append([*m, i % 13])
        if i in (20, 500) or i % 1500 == 1499: say(i + 1, 'of', n + nt, 'lakes')
    M = torch.tensor(M); R_, E_ = torch.meshgrid(RS, EL, indexing='ij'); T = torch.stack([(torch.exp(-.5 * ((R_ - m[0]) / .08) ** 2 - .5 * ((E_ - m[1]) / .4) ** 2) * (m[4] > 0)).float() for m in M[:n]]).to(dev); torch.manual_seed(0); g = torch.Generator(dev).manual_seed(1); rg = np.random.default_rng(1); net = Z.Reader().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=ST); tot = []; torch.set_grad_enabled(True)
    for k in range(ST):
        ix = rg.integers(0, n, 32); hz = torch.tensor(rg.choice([0., 15., 30.], 32), device=dev)
        with torch.no_grad(): x, _ = s.picture(Ys[ix].to(dev), hz, 3, g); x, t = (x * torch.tensor([1., 1., -1.], device=dev)[None, :, None, None], T[ix]) if rg.random() < .5 else (x, T[ix])
        l = (Fn.binary_cross_entropy_with_logits(net(x, hz.float()), t, reduction='none') * (1 + 30 * t)).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot.append(l.item())
        if k % 1000 == 999: say('step', k + 1, f'{np.mean(tot[-1000:]):.4f}')
    torch.set_grad_enabled(False); net.eval(); O = {}; fine = torch.deg2rad(torch.arange(-10., 10.01, .5, dtype=D)); print(f'\n{s.name}, {s.lines} lines, {nt} new lakes\nhiss  found | faint | timber bait shoal | left-right off by (middle, found fish)')
    for hz in (0., 15., 30.):
        v = []
        for i in range(n, n + nt):
            h = torch.tensor([hz], device=dev); x, V = s.picture(Ys[i:i + 1].to(dev), h, 3, torch.Generator(dev).manual_seed(i)); m = net(x, h.float())[0]; k = int(m.argmax()); r, e = RS[k // len(EL)].item(), EL[k % len(EL)].item(); q = M[i].tolist(); sd = float('nan')
            if q[4] and s.side: p = s.focus(V, s.bank(torch.full_like(fine, math.radians(e)), fine), cis(2 * F[:, None] * (r - 29.5) / C))[0, 0]; sd = abs(math.degrees(fine[int(p.argmax())].item()) - q[2])
            v.append((q[4], q[3], m.max().item(), abs(r - q[0]) < .2 and abs(e - q[1]) < .75, KINDS[int(q[6])], sd))
        cut = sorted(q[2] for q in v if not q[0]); cut = cut[int(.95 * len(cut))]; P = [q for q in v if q[0]]; ok = lambda q: q[3] and q[2] > cut; f = lambda S: 100 * sum(map(ok, S)) / max(1, len(S)); sd = sorted(q[5] for q in P if ok(q)); kd = {k: f([q for q in P if q[4] == k]) for k in KINDS}; O[int(hz)] = dict(found=f(P), faint=f([q for q in P if q[1] < -50]), kinds=kd, side_deg=sd[len(sd) // 2] if s.side else None); print(f'{hz:3.0f}  {f(P):4.0f}% | {O[int(hz)]["faint"]:4.0f}% | {kd["timber"]:3.0f}% {kd["bait"]:3.0f}% {kd["shoal"]:3.0f}% | ' + (f'{O[int(hz)]["side_deg"]:.1f} deg, {math.radians(O[int(hz)]["side_deg"]) * 96.8:.1f} ft' if s.side else 'cannot tell (guessing: 3 deg, 5 ft)'), flush=True)
    json.dump(dict(name=s.name, lines=s.lines, by_hiss=O), open('results/design_' + path.split('/')[-1], 'w'), indent=1); say('DONE')
