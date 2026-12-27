"""Small models that vote on where the fish is. One tiny network per frequency range (each sees only its own 5 views), then a tiny combiner that weighs their votes.
Compared with: the best single view with a plain threshold, one network that sees everything, and the combiner with parts removed.
Rules against cheating: whole lakes are kept apart, the alarm level is set on separate fish-free lakes (5% of scenes), and rock types 2 and 3 plus sloppy hardware are never trained on.
Nobody tells the models where the boulder is. The plain threshold IS told, or it would just point at the boulder. Usage: python votes.py <data folder> [seeds]"""
import glob, json, sys, time, torch, torch.nn as nn, torch.nn.functional as Fn
import hdr as H
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'; Y, Z = H.YG.float(), H.ZG.float(); NB = 6; BAND = ['270', '390', '450', '510', '630', '810']; d = sys.argv[1]; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
def load(n):
    L = [torch.load(f, map_location='cpu') for f in sorted(glob.glob(f'{d}/{n}-*.pt'))]; x = torch.stack([l['x'].float() for l in L]); fish = torch.stack([l['fish'].float() for l in L]); roi = torch.stack([l['roi'] for l in L]); return x, fish, roi   # [lake, 4 versions, 32 views, y, z], version 0 has no fish
DATA = {n: load(n) for n in ('train', 'check', 'limit', 'test', 'open', 'blocky', 'weeds', 'sloppy', 'bubbles', 'cobble', 'corner', 'ringing')}; mu = DATA['train'][0].mean((0, 1, 3, 4), keepdim=True)[0]; sd = DATA['train'][0].std((0, 1, 3, 4), keepdim=True)[0]; yy, zz = torch.meshgrid(Y, Z, indexing='ij'); POS = torch.stack([zz - 3.1])  # depth is known; position along the line is not given
def ready(n): x, f, r = DATA[n]; x = ((x - mu) / sd).flatten(0, 1); return torch.cat([x, POS[None].expand(len(x), -1, -1, -1)], 1), f.flatten(0, 1)
def target(f): r2 = (yy[None] - f[:, 0, None, None]) ** 2 + (zz[None] - f[:, 1, None, None]) ** 2; return torch.exp(-r2 / (2 * .07 ** 2))
def tiny(i, w=12): return nn.Sequential(nn.Conv2d(i, w, 5, padding=2), nn.GELU(), nn.Conv2d(w, w, 5, padding=4, dilation=2), nn.GELU(), nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.GELU(), nn.Conv2d(w, 1, 1))
class Votes(nn.Module):
    def __init__(s, bands=range(NB), joint=True): super().__init__(); s.b = list(bands); s.m = nn.ModuleList([tiny(6) for _ in s.b]); s.joint = tiny(3) if joint else None; n = len(s.b) + (1 if joint else 0); s.mix = nn.Sequential(nn.Conv2d(n, 8, 5, padding=2), nn.GELU(), nn.Conv2d(8, 1, 3, padding=1)); s.w = nn.Parameter(torch.ones(n) / n)
    def votes(s, x): v = [m(torch.cat([x[:, 5 * b:5 * b + 5], x[:, 32:]], 1)) for b, m in zip(s.b, s.m)]; return torch.cat(v + ([s.joint(x[:, 30:])] if s.joint else []), 1)
    def forward(s, x): v = s.votes(x); return (v * s.w[None, :, None, None]).sum(1, keepdim=True) + s.mix(v), v
class One(nn.Module):
    def __init__(s): super().__init__(); s.m = tiny(33, 28)
    def forward(s, x): o = s.m(x); return o, o
def flip(x, t): k = torch.rand(len(x), device=x.device) < 0; return x, t   # no mirroring: near and far sides of a boulder are not alike
def loss_(o, t): w = 1 + 60 * t; return (Fn.binary_cross_entropy_with_logits(o[:, 0], t, reduction='none') * w).mean()
def train(net, seed, epochs=45):
    torch.manual_seed(seed); net = net().to(DEV); x, f = ready('train'); t = target(f); cx, cf = ready('check'); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.02); n = len(x); bs = 32; steps = epochs * (n // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps); best = (-1, None)
    for e in range(epochs):
        net.train(); p = torch.randperm(n)
        for i in range(n // bs):
            k = p[i * bs:(i + 1) * bs]; a, b = x[k].to(DEV), t[k].to(DEV); g = (torch.randn(len(a), 33, 1, 1, device=DEV) * .25); g[:, 32:] = 0; drop = (torch.rand(len(a), NB, device=DEV) < .1).repeat_interleave(5, 1); a = a + g; a[:, :30] = a[:, :30].masked_fill(drop[..., None, None], 0.)   # sometimes lose a band, sometimes be a little louder
            o, v = net(a); l = loss_(o, b) + (.5 * sum(loss_(v[:, j:j + 1], b) for j in range(v.shape[1])) / v.shape[1] if v.shape[1] > 1 else 0); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if e % 5 == 4: s = found(maps(net, cx), cf, None); best = max(best, (s, {k: v.detach().clone() for k, v in net.state_dict().items()}), key=lambda q: q[0])
    net.load_state_dict(best[1]); return net
@torch.no_grad()
def maps(net, x, pick=None): net.eval(); out = []; [out.append((lambda r: (r[0][:, 0] if pick is None else r[1][:, pick]).cpu())(net(x[i:i + 64].to(DEV)))) for i in range(0, len(x), 64)]; return torch.cat(out)
def peaks(m, f): m = m.masked_fill((zz > 3.88)[None], -99.).flatten(1); v, i = m.max(1); at = torch.stack([yy.flatten()[i], zz.flatten()[i]], 1); return v, (at - f[:, :2]).norm(dim=1) < .15
def found(m, f, lim):  # lim: scores of fish-free scenes that set the alarm level; None = use this set's own
    v, ok = peaks(m, f); blank = f[:, 0] < -5; cut = torch.quantile(v[blank] if lim is None else lim, .95); r = ((v > cut) & ok & ~blank).sum().item() / (~blank).sum().item() * 100; return r if lim is None else (r, (v[blank] > cut).float().mean().item() * 100, cut)
def report(name, get, O):  # get(set name) -> maps
    x, f = ready('limit'); lm = peaks(get('limit'), f)[0][f[:, 0] < -5]; row = []
    for n in ('test', 'open', 'blocky', 'weeds', 'sloppy', 'bubbles', 'cobble', 'corner', 'ringing'): fs = DATA[n][1].flatten(0, 1); r, fa, _ = found(get(n), fs, lm); row.append((r, fa))
    O.setdefault(name, []).append(row)
if __name__ == '__main__':
    t0 = time.time(); O = {}; views_ = [f'{b} kHz {k}' for b in BAND for k in ('wide', 'pointed', 'wide adaptive', 'pointed adaptive', 'agreement')] + ['all bands wide', 'all bands pointed']; raw = {n: DATA[n][0].flatten(0, 1) for n in DATA}; mask = {n: DATA[n][2].repeat_interleave(4, 0) for n in DATA}
    def plain(j): return lambda n: raw[n][:, j].masked_fill(~mask[n], -99.)
    sc = [found(plain(j)('check'), DATA['check'][1].flatten(0, 1), None) for j in range(32)]; j = max(range(32), key=lambda j: sc[j]); report(f'best single view, plain threshold, told where the boulder is ({views_[j]})', plain(j), O)
    X = {n: ready(n)[0] for n in DATA if n != 'train'}
    for s in range(SEEDS):
        net = train(Votes, s); params = sum(p.numel() for p in net.parameters()); report(f'six specialists + wideband + combiner ({params:,} numbers)', lambda n: maps(net, X[n]), O)
        for b in range(NB + 1): report('   one specialist alone: ' + (BAND[b] + ' kHz' if b < NB else 'all bands joined'), lambda n, b=b: maps(net, X[n], b), O)
        report('   plain average of the votes', lambda n: sum(torch.sigmoid(maps(net, X[n], b)) for b in range(NB + 1)), O); one = train(One, s); report(f'one network that sees everything ({sum(p.numel() for p in one.parameters()):,} numbers)', lambda n: maps(one, X[n]), O); three = train(lambda: Votes([1, 2, 3]), s); report('only 390 + 450 + 510 kHz specialists', lambda n: maps(three, X[n]), O); print('seed', s, f'{time.time() - t0:.0f} s', flush=True)
    print(f"{'fish found % (false alarms %)':74s} {'boulder lakes':>14s} {'no boulder':>14s} {'mirror rock':>14s} {'weeds':>14s} {'sloppy parts':>14s} {'bubbles':>14s} {'small rock':>14s} {'corner':>14s} {'ringing':>14s}"); J = {}
    for n, r in O.items(): m = torch.tensor(r).mean(0); J[n] = m.tolist(); print(f'{n:74s}', *[f'{a:7.0f} ({b:3.0f})' .rjust(14) for a, b in m.tolist()])
    json.dump(J, open('results/results_votes.json', 'w'), indent=1); print('DONE')
