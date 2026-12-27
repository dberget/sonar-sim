"""A harder fish test for strip layouts, because the 13-lake test in designs.py was too easy (10 of 13 lakes near 100% for every design).
What is harder: 0 to 6 fish, many within 6 to 24 inches of the bottom, inside cover, or 8 to 20 inches from another fish; lakes mix two or three kinds of clutter; small fish and debris that are NOT counted as fish; fish are three glints with random strength, not one point;
the water's speed of sound is off by about 0.4% and every wire is off by about 1 dB and 8 degrees, and the software is told neither. Every fish must be marked by itself. Alarm level set on the other half of the test lakes at one false mark per five pictures.
Still easy or missing: still boat, fish hold still for all three pings, all about 100 ft out, only the forward strip, same kinds of lakes in practice and test.
Usage: python hardlakes.py <pieces.json> <practice lakes> <test lakes> <steps>"""
import json, math, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import zoom12 as Z
from designs import Rig, dev, D, CC, F, DF, C, RS, EL, cis, TAU
from lakes13 import KINDS, sector
COVER = ('timber', 'weeds', 'rock', 'bait'); PINGS = 3

def scene(seed):
    """-> scatterers, strengths, fish [x, y, z, place, has a close neighbor], speed-of-sound ratio, clutter kinds"""
    g = np.random.default_rng(seed); kind = KINDS[seed % 13]; ch, bed = sector(kind, seed); kinds = [kind]
    for k in g.choice(['timber', 'weeds', 'rocks', 'bait', 'surface'], int(g.choice([0, 1, 2], p=[.25, .45, .3])), replace=False):
        if k in kinds: continue
        c2, bed2 = sector(k, seed + 7_000_000 + len(kinds)); kinds.append(str(k))
        for p, a, lab in c2:
            if lab == 'bed': continue
            p = p.copy()
            if lab in ('timber', 'weeds', 'rock'): p[:, 2] += bed(p[:, 0], p[:, 1]) - bed2(p[:, 0], p[:, 1])   # stand it on this lake's bottom
            ch.append((p, a, lab))
    cover = [c[0] for c in ch if c[2] in COVER and len(c[0])]; fish = []
    def inside(p):
        r = np.linalg.norm(p); e, a = math.degrees(math.asin(p[2] / r)), math.degrees(math.atan2(p[0], p[1])); return 28.4 < r < 30.8 and 1.8 < e < 12.2 and abs(a) < 7 and p[2] < bed(p[0], p[1]) - .12
    def put(where):
        for _ in range(60):
            if where == 'cover': c = cover[g.integers(len(cover))]; p = c[g.integers(len(c))] + g.normal(0, .2, 3)
            else:
                r, e, a = g.uniform(28.4, 30.8), math.radians(g.uniform(2, 9)), math.radians(g.uniform(-7, 7)); p = np.array([r * math.cos(e) * math.sin(a), r * math.cos(e) * math.cos(a), r * math.sin(e)])
                if where == 'bottom': p[2] = bed(p[0], p[1]) - g.uniform(.15, .6)
            if inside(p): return p
    n = 0 if g.random() < .2 else int(g.integers(1, 7))
    while len(fish) < n:
        where = str(g.choice(['bottom', 'cover', 'open'], p=[.4, .3, .3])); where = 'open' if where == 'cover' and not cover else where
        if fish and g.random() < .35:   # a buddy 8 to 20 inches away
            o = fish[g.integers(len(fish))]; v = g.normal(size=3); p = o[0] + v / np.linalg.norm(v) * g.uniform(.2, .5); where = o[1]
            if not inside(p): continue
        else: p = put(where)
        if p is None: p, where = put('open'), 'open'
        if p is None: n -= 1; continue
        fish.append((p, where))
    P, A = [c[0] for c in ch], [c[1].astype(complex) for c in ch]
    glint = lambda m: (g.normal(size=m) + 1j * g.normal(size=m)) / math.sqrt(2 * m)
    for p, _ in fish: h = g.uniform(0, TAU); d = np.array([math.cos(h), math.sin(h), 0.]); P.append(p + np.outer([-.09, 0, .09], d)); A.append(Z.weight(g.uniform(-55, -40)) * glint(3))
    for _ in range(int(g.integers(0, 9))):   # small fish and debris: real echoes, not targets
        p = put('open')
        if p is not None: P.append(p[None]); A.append(Z.weight(g.uniform(-68, -54)) * glint(1))
    return np.concatenate(P), np.concatenate(A), fish, 1 + float(np.clip(g.normal(0, .004), -.01, .01)), kinds

class Hard(Rig):
    def record(s, seed):
        P, A, fish, v, kinds = scene(seed); g = np.random.default_rng(seed + 99); P, A = torch.tensor(P, device=dev), torch.tensor(A, device=dev).to(CC); R = P.norm(dim=1); ok = (P[:, 1] + P[:, 2] > 0) & (P[:, 2] > -.6); P, A, R = P[ok], A[ok], R[ok]
        sx, q = P[:, 0] / R * v, (P[:, 1] - P[:, 2]) / math.sqrt(2) / R * v; dr, r_ = R * v - 29.5, R.float(); Y = torch.zeros(s.n, len(F), dtype=CC, device=dev); st = (-2 * DF * dr / C).float()[:, None] * torch.arange(250, device=dev)[None]; st = torch.polar(torch.ones_like(st), TAU * torch.remainder(st, 1))
        for k in range(0, len(F), 250): f = F[k:k + 250]; h = s.ears(f, q, sx); t = (h * s.tx[:, None, None]).sum(0); w = (A * cis(-2 * F[k] * dr / C))[:, None] * ((10 / r_[:, None]) ** 2 * 10 ** (-Z.AL * (f[None].float() / 1e6) ** 2 * r_[:, None] / 10)) * st[:, :len(f)] * t; Y[:, k:k + 250] = torch.einsum('lpf,pf->lf', h, w)
        bad = 10 ** (g.normal(0, 1, s.n) / 20) * np.exp(1j * np.radians(g.normal(0, 8, s.n))); T = []
        for i, (p, where) in enumerate(fish):   # where it shows up on this unit's screen
            r = np.linalg.norm(p); a = math.atan2(p[0], p[1]) if s.side else 0.; m = (p[1] - p[2]) / r * v; e = math.degrees(math.acos(min(1, m / math.hypot(math.cos(a), 1))) - math.atan2(1, math.cos(a))); near = min([np.linalg.norm(p - o[0]) for j, o in enumerate(fish) if j != i] or [9.]); T.append((r * v, e, math.degrees(math.atan2(p[0], p[1])), where, near < .51))
        return Y * s.G * torch.tensor(bad, device=dev).to(CC)[:, None], T, kinds
    def look(s, Y, hz, g):
        V, h = s.seen(Y, hz, PINGS, g); P = s.focus(V, s.B, s.R) * (DF * Z.EVEN) ** 2 / (h[:, None, None] * s.e0[None, None]).float(); P = P.reshape(len(Y), len(RS), len(EL), len(s.AZ)).permute(0, 3, 1, 2).float(); m = P.amax(1, keepdim=True); return torch.cat([torch.log10(P + 1) / 2, torch.log10(m * 10 ** (hz[:, None, None, None].float() / 10) + .1) / 2], 1), V   # every side slice, then the scene's own loudness

def reader(slices): net = Z.Reader(); net.a[0] = nn.Conv2d(slices + 3, 48, 3, padding=1); return net.to(dev)
def target(T):
    R_, E_ = torch.meshgrid(RS, EL, indexing='ij'); t = torch.zeros(len(RS), len(EL))
    for f in T: t = torch.maximum(t, torch.exp(-.5 * ((R_ - f[0]) / .06) ** 2 - .5 * ((E_ - f[1]) / .22) ** 2).float())
    return t
def marks(m): top = Fn.max_pool2d(m[None, None], (5, 5), 1, 2)[0, 0]; i, j = torch.where((m == top) & (m > -6)); return sorted([(m[a, b].item(), RS[a].item(), EL[b].item()) for a, b in zip(i.tolist(), j.tolist())], reverse=True)[:40]
def pair_up(M, T):   # each mark may claim one fish: within 8 inches of distance and half a degree (10 inches) up or down
    free, o = set(range(len(T))), []
    for q, r, e in M:
        c = [(abs(r - T[i][0]) / .2 + abs(e - T[i][1]) / .5, i) for i in free if abs(r - T[i][0]) < .2 and abs(e - T[i][1]) < .5]; i = min(c)[1] if c else -1; free.discard(i); o.append((q, i, r, e))
    return o

if __name__ == '__main__':
    path, n, nt, ST = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); torch.set_grad_enabled(False); s = Hard(path); say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True); say('ready'); Ys, M = torch.zeros(n + nt, s.n, len(F), dtype=CC), []
    for i in range(n + nt):
        y, T, kinds = s.record((20_000_000 if i < n else 30_000_000 - n) + i); Ys[i] = y.cpu(); M.append((T, kinds))
        if i in (20, 500) or i % 1500 == 1499: say(i + 1, 'of', n + nt, 'lakes')
    torch.save(Ys[n:].clone(), 'echoes_' + path.split('/')[-1][:-5] + '.pt')   # test lakes' raw echoes, so other software can read the same ones
    W = torch.stack([target(m[0]) for m in M[:n]]).to(dev); torch.manual_seed(0); g = torch.Generator(dev).manual_seed(1); rg = np.random.default_rng(1); A = len(s.AZ); net = reader(A); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=ST); tot = []; torch.set_grad_enabled(True); flip = list(range(A))[::-1] + [A]
    for k in range(ST):
        ix = rg.integers(0, n, 32); hz = torch.tensor(rg.choice([0., 15., 30.], 32), device=dev)
        with torch.no_grad(): x, _ = s.look(Ys[ix].to(dev), hz, g); x = x[:, flip] if rg.random() < .5 else x
        l = (Fn.binary_cross_entropy_with_logits(net(x, hz.float()), W[ix], reduction='none') * (1 + 40 * W[ix])).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot.append(l.item())
        if k % 1000 == 999: say('step', k + 1, f'{np.mean(tot[-1000:]):.4f}')
    torch.set_grad_enabled(False); net.eval(); fine = torch.deg2rad(torch.arange(-10., 10.01, .5, dtype=D)); O = {}; print(f'\n{s.name}, {nt} new hard lakes\nhiss  fish found (likely range) | open  bottom  cover | close buddies | count right | blank lakes clean | left-right off by')
    for hz in (0., 15., 30.):
        L = []
        for i in range(n, n + nt):
            h = torch.tensor([hz], device=dev); x, V = s.look(Ys[i:i + 1].to(dev), h, torch.Generator(dev).manual_seed(i)); o = pair_up(marks(net(x, h.float())[0].cpu()), M[i][0]); sd = {}
            if s.side:
                for q, f, r, e in o:
                    if f >= 0: p = s.focus(V, s.bank(torch.full_like(fine, math.radians(e)), fine), cis(2 * F[:, None] * (r - 29.5) / C))[0, 0]; sd[f] = abs(math.degrees(fine[int(p.argmax())].item()) - M[i][0][f][2])
            L.append((o, M[i][0], sd))
        def cut(S): w = sorted((q for o, _, _ in S for q, f, _, _ in o if f < 0), reverse=True); k = int(.2 * len(S)); return w[k] if len(w) > k else -9.
        cs = (cut(L[1::2]), cut(L[::2])); rows = []; per = []
        for j, (o, T, sd) in enumerate(L):
            on = [q for q in o if q[0] > cs[j % 2]]; hit = {f for _, f, _, _ in on}; per.append((len([f for f in hit if f >= 0]), len(T), len(on))); rows += [(f in hit, T[f][3], T[f][4], sd.get(f)) for f in range(len(T))]
        per = np.array(per); pc = lambda S: 100 * sum(r[0] for r in S) / max(1, len(S)); bs = [100 * (b := per[rg.integers(0, nt, nt)])[:, 0].sum() / b[:, 1].sum() for _ in range(1000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); sides = sorted(r[3] for r in rows if r[0] and r[3] is not None); w = {k: pc([r for r in rows if r[1] == k]) for k in ('open', 'bottom', 'cover')}; b = pc([r for r in rows if r[2]]); cnt = 100 * (per[:, 1] == per[:, 2]).mean(); bl = per[per[:, 1] == 0]
        O[int(hz)] = dict(found=pc(rows), range95=[lo, hi], **w, buddies=b, count_right=cnt, blank_clean=100 * float((bl[:, 2] == 0).mean()), side_deg=sides[len(sides) // 2] if sides else None, fish=len(rows), per_lake=per.tolist()); print(f'{hz:3.0f}  {pc(rows):4.0f}% ({lo:.0f}-{hi:.0f}) | {w["open"]:3.0f}% {w["bottom"]:3.0f}% {w["cover"]:3.0f}% | {b:3.0f}% | {cnt:3.0f}% | {O[int(hz)]["blank_clean"]:3.0f}% | ' + (f'{O[int(hz)]["side_deg"]:.1f} deg' if sides else 'cannot tell'), flush=True)
    tag = path.split('/')[-1][:-5]; json.dump(dict(name=s.name, by_hiss=O), open(f'results/hard_{tag}.json', 'w')); torch.save(net.state_dict(), f'results/hard_{tag}.pt'); say('DONE')
