"""A small model that works on the raw echoes, not on a picture. For every spot in the water it gets what 4 senders x 12 receivers x 6 frequency ranges heard at the exact moment an echo from that spot
would arrive, WITH the wave timing (phase) a picture throws away. It learns its own listening beams, compares them, and says fish or no fish. Same lakes, same alarm rule and same exam as votes.py.
Training also shakes the receiver errors, loses bands and changes loudness, so it cannot lean on one perfect setup. Usage: python listen.py <data folder> [seeds] [epochs]"""
import glob, json, math, sys, time, torch, torch.nn as nn, torch.nn.functional as Fn
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'; d = sys.argv[1]; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 2; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 30
c, TA = 1480., math.radians(30); FB = torch.tensor([270e3, 390e3, 450e3, 510e3, 630e3, 810e3], dtype=torch.float64); DF = 16e6 / 2 ** 18; FC = torch.round(FB / DF) * DF; ROW = torch.tensor([-79.2, -61.2, -52.5, -39.7, -25., -8.2, 2.3, 26.3, 39.3, 56., 61.3, 80.8], dtype=torch.float64); ROW = (ROW - ROW[0]) / 1e3; SND = ROW[-1] / 2 + torch.tensor([-.04, -.0133, .0133, .04], dtype=torch.float64)
Y = torch.arange(-1.2, 1.21, .04, dtype=torch.float64); Z = torch.arange(2.2, 4.01, .04, dtype=torch.float64); bar = lambda s: torch.stack([-s * math.sin(TA), .5 + s * math.cos(TA)], -1); RX, TX = bar(ROW), bar(SND); OFF = torch.arange(-2, 3, dtype=torch.float64) * 8e-6
def load(n): L = [torch.load(f, map_location='cpu') for f in sorted(glob.glob(f'{d}/{n}-*.pt'))]; return dict(raw=torch.stack([l['raw'] for l in L]), fish=torch.stack([l['fish'].float() for l in L]), roi=torch.stack([l['roi'] for l in L]), YB=[l['YB'] for l in L], T0=[l['T0'] for l in L], i0=[l['i0'] for l in L])
def geometry(YB, T0, i0, ys, zs):  # which sample and what phase for every spot, sender and receiver (worked out in double precision, used in single)
    p = torch.stack(torch.meshgrid(ys + YB, zs, indexing='ij'), -1); t = (p[..., None, :] - TX).norm(dim=-1)[..., :, None] + (p[..., None, :] - RX).norm(dim=-1)[..., None, :]; tau = t / c - T0; ph = torch.remainder(FC[None, None, None, None] * tau[..., None], 1.) * 2 * math.pi; i = (((tau[..., None] + OFF) * 1e6 - i0) / 8).round().long().clamp(0, 607); return i, torch.stack([torch.cos(ph), torch.sin(ph)], -1).float()
class Listen(nn.Module):
    def __init__(s, beams=28, w=40, phase=True):
        super().__init__(); s.phase = phase; a = torch.linspace(-.9, .9, beams) ** 3 * .35; pos = torch.cat([(ROW[None] + SND[:, None]).flatten()[None]]).float()[0]; pos = pos - pos.mean(); k = 2 * math.pi * FC.float()[:, None, None] / c; g = k * a[None, :, None] * pos[None, None]; win = torch.hann_window(50)[1:-1] if False else torch.ones(48); s.wr = nn.Parameter(torch.cos(g) * win / 48 + .002 * torch.randn(6, beams, 48)); s.wi = nn.Parameter(torch.sin(g) * win / 48 + .002 * torch.randn(6, beams, 48)); s.beams = beams
        s.mix = nn.Sequential(nn.Conv2d(beams * 6 * 2 + 12 + 1, w, 1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.GELU(), nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.GELU(), nn.Conv2d(w, 1, 1))
    def forward(s, raw, idx, rot, zz):  # raw [B,4,12,6,608,2]; idx [B,y,z,4,12,5]; rot [B,y,z,4,12,6,2]
        B, ny, nz = idx.shape[:3]; r = raw.permute(0, 1, 2, 4, 3, 5).reshape(B * 48, 608, 12); ix = idx.permute(0, 3, 4, 1, 2, 5).reshape(B * 48, ny * nz * 5); v = torch.gather(r, 1, ix[..., None].expand(-1, -1, 12)).reshape(B, 48, ny, nz, 5, 6, 2); q = rot.permute(0, 3, 4, 1, 2, 5, 6).reshape(B, 48, ny, nz, 1, 6, 2); re, im = v[..., 0] * q[..., 0] - v[..., 1] * q[..., 1], v[..., 0] * q[..., 1] + v[..., 1] * q[..., 0]
        if not s.phase: re, im = (re ** 2 + im ** 2).sqrt(), torch.zeros_like(im)   # the control: same model with the timing thrown away
        br = torch.einsum('bmyzkj,jfm->bjfyzk', re, s.wr) - torch.einsum('bmyzkj,jfm->bjfyzk', im, s.wi); bi = torch.einsum('bmyzkj,jfm->bjfyzk', re, s.wi) + torch.einsum('bmyzkj,jfm->bjfyzk', im, s.wr); p = br ** 2 + bi ** 2; tot = (re ** 2 + im ** 2).mean(1)  # [b,y,z,k,j]
        e = torch.log(tot.mean(-2) + .02).permute(0, 3, 1, 2); P = torch.log(p.mean(-1) + 3e-4).reshape(B, -1, ny, nz); mid = torch.log(p[..., 2] + 3e-4).reshape(B, -1, ny, nz); n = torch.log(tot[..., 2, :] + .02).permute(0, 3, 1, 2); rel = e.repeat_interleave(s.beams, 1); return s.mix(torch.cat([(P - .5 * rel) / 2, (mid - rel) / 3, e / 3, n / 3, zz[:, None] - 3.1], 1))[:, 0]
def batch(D, G, k, crop=None, aug=False):  # k: list of (lake, version)
    raw = torch.stack([D['raw'][i, v] for i, v in k]).to(DEV).float(); I, R, T, ZZ = [], [], [], []
    for (i, v) in k:
        g = G[i]; a = int(torch.randint(0, 61 - crop + 1, (1,))) if crop else 0; b = int(torch.randint(0, 46 - crop + 1, (1,))) if crop else 0; sy, sz = slice(a, a + crop if crop else 61), slice(b, b + crop if crop else 46); I.append(g[0][sy, sz]); R.append(g[1][sy, sz]); f = D['fish'][i, v]; ry = Y[sy].float()[:, None] - f[0]; rz = Z[sz].float()[None] - f[1]; T.append(torch.exp(-(ry ** 2 + rz ** 2) / (2 * .07 ** 2))); ZZ.append(Z[sz].float()[None].expand(ry.shape[0], -1))
    if aug:
        n = len(k); e = torch.randn(n, 16, 6, 2, device=DEV); amp = 10 ** (e[..., 0] * .06); ph = e[..., 1] * .10; cr, ci = amp * torch.cos(ph), amp * torch.sin(ph); tr, ti, rr, ri = cr[:, 12:], ci[:, 12:], cr[:, :12], ci[:, :12]; gr = tr[:, :, None] * rr[:, None] - ti[:, :, None] * ri[:, None]; gi = tr[:, :, None] * ri[:, None] + ti[:, :, None] * rr[:, None]; gr, gi = gr[..., None], gi[..., None]; raw = torch.stack([raw[..., 0] * gr - raw[..., 1] * gi, raw[..., 0] * gi + raw[..., 1] * gr], -1); raw = raw * 10 ** (torch.randn(n, 1, 1, 1, 1, 1, device=DEV) * .12); raw = raw * (torch.rand(n, 1, 1, 6, 1, 1, device=DEV) > .08) + .3 * torch.randn_like(raw)
    return raw, torch.stack(I).to(DEV), torch.stack(R).to(DEV), torch.stack(ZZ).to(DEV), torch.stack(T).to(DEV)
@torch.no_grad()
def maps(net, D, G): net.eval(); n = len(D['fish']); ks = [(i, v) for i in range(n) for v in range(4)]; return torch.cat([net(*batch(D, G, ks[j:j + 8])[:4]).float().cpu() for j in range(0, len(ks), 8)])
zz_, yy_ = Z.float()[None].expand(61, -1), Y.float()[:, None].expand(-1, 46)
def peaks(m, f): m = m.masked_fill((zz_ > 3.88)[None], -99.).flatten(1); v, i = m.max(1); at = torch.stack([yy_.flatten()[i], zz_.flatten()[i]], 1); return v, (at - f[:, :2]).norm(dim=1) < .15
def found(m, D, lim=None): f = D['fish'].flatten(0, 1); v, ok = peaks(m, f); bl = f[:, 0] < -5; cut = torch.quantile(v[bl] if lim is None else lim, .95); hit = (v > cut) & ok; r = hit[~bl].float().mean().item() * 100; return r, (v[bl] > cut).float().mean().item() * 100, hit[~bl], f[~bl]
def train(S, G, seed, phase=True):
    torch.manual_seed(seed); net = Listen(phase=phase).to(DEV); D = S['train']; n = len(D['fish']); ks = [(i, v) for i in range(n) for v in range(4)]; bs = 12; st = EP * (len(ks) // bs); opt = torch.optim.AdamW([dict(params=[net.wr, net.wi], lr=4e-4, weight_decay=0.), dict(params=net.mix.parameters(), lr=3e-3)], weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [8e-4, 4e-3], total_steps=st); best = (-1, None); t0 = time.time()
    for e in range(EP):
        net.train(); p = torch.randperm(len(ks)).tolist(); tot = 0.
        for j in range(len(ks) // bs): *x, t = batch(D, G['train'], [ks[q] for q in p[j * bs:(j + 1) * bs]], 36, True); o = net(*x); l = (Fn.binary_cross_entropy_with_logits(o, t, reduction='none') * (1 + 60 * t)).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); sch.step(); tot += l.item()
        if e % 4 == 3 or e == EP - 1: r = found(maps(net, S['check'], G['check']), S['check'])[0]; print(f'   seed {seed} pass {e + 1}: loss {tot / (len(ks) // bs):.4f}, check lakes {r:.0f}% found, {time.time() - t0:.0f} s', flush=True); best = max(best, (r, {k: v.detach().clone() for k, v in net.state_dict().items()}), key=lambda q: q[0])
    net.load_state_dict(best[1]); return net
if __name__ == '__main__':
    S = {n: load(n) for n in ('train', 'check', 'limit', 'test', 'open', 'blocky', 'weeds', 'sloppy', 'bubbles', 'cobble', 'corner', 'ringing')}; G = {n: [geometry(a, b, i, Y, Z) for a, b, i in zip(D['YB'], D['T0'], D['i0'])] for n, D in S.items()}; O = {}; KIND = ['panfish', 'perch or walleye', 'bass', 'pike']
    for phase in (True, False):
        for s in range(SEEDS if phase else 1):
            net = train(S, G, s, phase); name = f'raw echoes ({sum(p.numel() for p in net.parameters()):,} numbers)' if phase else 'same model, wave timing thrown away'; f = S['limit']['fish'].flatten(0, 1); lim = peaks(maps(net, S['limit'], G['limit']), f)[0][f[:, 0] < -5]; row = {}
            for n in ('test', 'open', 'blocky', 'weeds', 'sloppy', 'bubbles', 'cobble', 'corner', 'ringing'):
                r, fa, hit, ff = found(maps(net, S[n], G[n]), S[n], lim); row[n] = (r, fa)
                if n == 'test': turn = torch.rad2deg(ff[:, 4].abs()) % 180; turn = torch.minimum(turn, 180 - turn); pc = lambda m: f'{hit[m].float().mean().item() * 100:.0f}% of {int(m.sum())}'; print('   new lakes by kind:', {k: pc(ff[:, 5] == i) for i, k in enumerate(KIND)}, '| within 30 cm of the boulder', pc(ff[:, 2] < .3), '| side-on (under 30 deg)', pc(turn < 30), '| end-on (over 60)', pc(turn > 60), flush=True)
            O.setdefault(name, []).append(row); print(name, {k: f'{a:.0f}% found, {b:.0f}% false' for k, (a, b) in row.items()}, flush=True)
            if phase and s == 0: torch.save(net.state_dict(), 'results/listen.pt')
    json.dump(O, open('results/results_listen.json', 'w'), indent=1); print('DONE')
