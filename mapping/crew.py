"""A crew of small models that runs the sonar. PILOT picks the next ping: how to split the sound over six frequency ranges and four senders, which spots to aim at, which to keep quiet.
LISTENER hears the raw echoes from 12 receivers. MAP KEEPER holds the belief about where a fish could be, and the Pilot reads it before the next ping. Trained together, end to end:
echoes add, so the echo of ANY ping can be built from the recorded four-sender lakes, and the Pilot learns straight from whether its ping helped. Every ping has the same energy, plus fresh noise.
Compared with the same Listener and Map Keeper given a fixed ping order (the best one training can find) and plain identical pings. So any gain is the steering itself. Nothing moves between pings.
Usage: python crew.py <data folder> [passes] [pings]"""
import glob, json, math, sys, time, torch, torch.nn as nn, torch.nn.functional as Fn
import listen as Li
from listen import DEV, FC, TX, RX, ROW, c
EP = int(sys.argv[2]) if len(sys.argv) > 2 else 24; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 6; SIG = 3.; Y = torch.arange(-1.2, 1.21, .06, dtype=torch.float64); Z = torch.arange(2.2, 3.91, .06, dtype=torch.float64); NY, NZ = len(Y), len(Z); CT = TX.mean(0); yy, zz = torch.meshgrid(Y.float(), Z.float(), indexing='ij'); OFF = torch.tensor([-2., -1., 0., 1., 2.], dtype=torch.float64) * 16e-6   # together they cover the whole 6 cm between spots
def geometry(YB, T0, i0):
    p = torch.stack(torch.meshgrid(Y + YB, Z, indexing='ij'), -1).reshape(-1, 2); ti = (p[:, None] - TX[None]).norm(dim=-1) / c; tc = (p - CT).norm(dim=-1) / c; tr = (p[:, None] - RX[None]).norm(dim=-1) / c; tau = tc[:, None] + tr - T0; cs = lambda cyc: torch.stack([torch.cos(2 * math.pi * cyc), torch.sin(2 * math.pi * cyc)], -1).float()
    return (((tau[..., None] + OFF) * 1e6 - i0) / 8).round().long().clamp(0, 607), cs(torch.remainder(FC * tau[..., None], 1.)), cs(torch.remainder(FC * (ti - tc[:, None])[..., None], 1.))   # samples, receive phase, each sender's head start
cm = lambda a, b: torch.stack([a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1], a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]], -1)
class Crew(nn.Module):
    def __init__(s, pilot='pilot', F=14, w=24, K=4):
        super().__init__(); s.kind, s.K = pilot, K; a = torch.linspace(-.9, .9, F) ** 3 * .4; pos = ROW.float() - ROW.float().mean(); g = 2 * math.pi * FC.float()[:, None, None] / c * a[None, :, None] * pos[None, None]; s.br, s.bi = nn.Parameter(torch.cos(g) / 12), nn.Parameter(torch.sin(g) / 12); s.F = F
        s.ear = nn.Sequential(nn.Conv2d(F * 6 + 12 + 1 + w, 48, 1), nn.GELU(), nn.Conv2d(48, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=2, dilation=2)); s.gate = nn.Conv2d(2 * w, w, 1); s.head = nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 1, 1)); s.w = w
        if pilot == 'pilot': s.look = nn.Conv2d(w + 1, K, 3, padding=1); s.plan = nn.Sequential(nn.Linear(w + K + NP, 48), nn.GELU(), nn.Linear(48, (K + 1) * 6 * 2))
        if pilot == 'fixed': s.order = nn.Parameter(torch.randn(NP, 6, 4, 2) * .3 + torch.tensor([.6, 0.]))
    def ping(s, h, lg, k, head):  # -> sound sent: [batch, band, sender, re/im], total energy 1
        B = len(h)
        if s.kind == 'plain': w = torch.zeros(B, 6, 4, 2, device=h.device); w[:, :, 1, 0] = 1
        elif s.kind == 'fixed': w = s.order[k][None].expand(B, -1, -1, -1)
        else:
            m = torch.cat([h, lg[:, None]], 1); a = torch.softmax(s.look(m).flatten(2), -1); aim = torch.einsum('bkp,bpijr->bkjir', a, head); aim = aim / (aim.pow(2).sum((-1, -2), keepdim=True) + 1e-4).sqrt(); wide = torch.zeros(B, 1, 6, 4, 2, device=h.device); wide[:, :, :, 1, 0] = 1; one = torch.zeros(B, NP, device=h.device); one[:, k] = 1; q = s.plan(torch.cat([h.mean((2, 3)), torch.einsum('bkp,bp->bk', a, lg.flatten(1)) / 5, one], 1)).reshape(B, s.K + 1, 6, 2); q = q + torch.tensor([.5, 0.], device=h.device) * torch.tensor([1.] + [.0] * (s.K - 1) + [1.], device=h.device)[None, :, None, None]; w = cm(torch.cat([aim, wide], 1), q[:, :, :, None].expand(-1, -1, -1, 4, -1)).sum(1)
        return w / (w.pow(2).sum((1, 2, 3), keepdim=True) + 1e-9).sqrt() * 6 ** .5
    def forward(s, raw, idx, rot, head, log=None):  # raw [B,4,12,6,608,2]
        B = len(raw); P = NY * NZ; h = torch.zeros(B, s.w, NY, NZ, device=raw.device); lg = torch.zeros(B, NY, NZ, device=raw.device); out = []; dep = (zz.to(raw.device) - 3.1)[None, None].expand(B, 1, -1, -1); ix = idx.permute(0, 2, 1, 3).reshape(B * 12, P * len(OFF), 1).expand(-1, -1, 12)
        for k in range(NP):
            w = s.ping(h, lg, k, head); W = w.permute(0, 2, 1, 3)[:, :, None, :, None]; e = cm(W.expand(-1, -1, 12, -1, 608, -1), raw).sum(1) + SIG * torch.randn(B, 12, 6, 608, 2, device=raw.device) * .7071; v = torch.gather(e.permute(0, 1, 3, 2, 4).reshape(B * 12, 608, 12), 1, ix).reshape(B, 12, P, len(OFF), 6, 2); v = cm(v, rot.permute(0, 2, 1, 3, 4)[:, :, :, None].expand(-1, -1, -1, len(OFF), -1, -1))
            re, im = v[..., 0], v[..., 1]; f = lambda a, b: torch.einsum('bmpoj,jfm->bjfpo', a, b); pw = ((f(re, s.br) - f(im, s.bi)) ** 2 + (f(re, s.bi) + f(im, s.br)) ** 2); pw = .5 * pw.mean(-1) + .5 * pw.amax(-1); tot = torch.log((re ** 2 + im ** 2).mean((1, 3)) + .5).permute(0, 2, 1); Wp = w.permute(0, 2, 1, 3)[:, None]; hl = torch.stack([head[..., 0], -head[..., 1]], -1); lit = torch.log(cm(Wp.expand_as(head), hl).sum(2).pow(2).sum(-1) + 1e-2).permute(0, 2, 1)   # how much of this ping reaches each spot
            x = torch.cat([((torch.log(pw + .02) - .5 * tot[:, :, None]) / 2).reshape(B, -1, NY, NZ), tot.reshape(B, 6, NY, NZ) / 3, lit.reshape(B, 6, NY, NZ) / 2, dep, h], 1); n = s.ear(x); g = torch.sigmoid(s.gate(torch.cat([h, n], 1))); h = h + g * torch.tanh(n); lg = s.head(h)[:, 0]; out.append(lg)
            if log is not None: log.append(w.detach().cpu())
        return torch.stack(out, 1)
def batch(D, G, ks, aug=False):
    raw = torch.stack([D['raw'][i, v] for i, v in ks]).to(DEV).float(); g = [G[i] for i, _ in ks]; f = torch.stack([D['fish'][i, v, :2] for i, v in ks]); t = torch.exp(-((yy[None] - f[:, 0, None, None]) ** 2 + (zz[None] - f[:, 1, None, None]) ** 2) / (2 * .08 ** 2))
    if aug: n = len(ks); e = torch.randn(n, 16, 6, 2, device=DEV); amp, ph = 10 ** (e[..., 0] * .05), e[..., 1] * .08; q = torch.stack([amp * torch.cos(ph), amp * torch.sin(ph)], -1); raw = cm(raw, cm(q[:, 12:, None].expand(-1, -1, 12, -1, -1), q[:, None, :12].expand(-1, 4, -1, -1, -1))[..., None, :].expand_as(raw)) * 10 ** (torch.randn(n, 1, 1, 1, 1, 1, device=DEV) * .12)
    return raw, *[torch.stack([q[j] for q in g]).to(DEV) for j in range(3)], t.to(DEV)
def peaks(m, f): v, i = m.flatten(1).max(1); at = torch.stack([yy.flatten()[i], zz.flatten()[i]], 1); return v, (at - f[:, :2]).norm(dim=1)
@torch.no_grad()
def run(net, D, G, log=None): net.eval(); torch.manual_seed(5); ks = [(i, v) for i in range(len(D['fish'])) for v in range(4)]; return torch.cat([net(*batch(D, G, ks[j:j + 16])[:4], log=log).float().cpu() for j in range(0, len(ks), 16)])
def score(m, D, lim=None): f = D['fish'].flatten(0, 1); v, far = peaks(m, f); bl = f[:, 0] < -5; cut = torch.quantile(v[bl] if lim is None else lim, .95); hit = (v > cut) & (far < .15); return hit[~bl].float().mean().item() * 100, (v[bl] > cut).float().mean().item() * 100, far[~bl][hit[~bl]].median().item() * 100 if hit[~bl].any() else float('nan')
if __name__ == '__main__':
    names = [n for n in ('train', 'check', 'limit', 'test', 'open', 'blocky', 'weeds', 'sloppy', 'bubbles', 'cobble', 'corner', 'ringing') if glob.glob(f'{sys.argv[1]}/{n}-*.pt')]; S = {n: Li.load(n) for n in names}; print({n: len(D['fish']) for n, D in S.items()}); G = {n: [geometry(a, b, i) for a, b, i in zip(D['YB'], D['T0'], D['i0'])] for n, D in S.items()}; D = S['train']; KS = [(i, v) for i in range(len(D['fish'])) for v in range(4)]; O = {}; bs = 16; print(len(KS), 'training scenes on', DEV, flush=True)
    for kind, label in (('pilot', 'the crew: Pilot chooses every ping'), ('fixed', 'same ears and map, best fixed ping order'), ('plain', 'same ears and map, identical plain pings')):
        torch.manual_seed(0); net = Crew(kind).to(DEV); st = EP * (len(KS) // bs); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=st); best = (-1, None); t0 = time.time(); wt = torch.linspace(.4, 1.6, NP, device=DEV)[None, :, None, None]
        for e in range(EP):
            net.train(); p = torch.randperm(len(KS)).tolist(); tot = 0.
            for j in range(len(KS) // bs): *x, t = batch(D, G['train'], [KS[q] for q in p[j * bs:(j + 1) * bs]], True); o = net(*x); t = t[:, None].expand_as(o); l = (Fn.binary_cross_entropy_with_logits(o, t, reduction='none') * (1 + 40 * t) * wt).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot += l.item()
            if e % 4 == 3 or e == EP - 1: r = score(run(net, S['check'], G['check'])[:, -1], S['check'])[0]; print(f'   {kind} pass {e + 1}: loss {tot / (len(KS) // bs):.4f}, check lakes {r:.0f}% found, {time.time() - t0:.0f} s', flush=True); best = max(best, (r, {k: v.detach().clone() for k, v in net.state_dict().items()}), key=lambda q: q[0])
        net.load_state_dict(best[1]); torch.save(best[1], f'results/crew_{kind}.pt'); lm = run(net, S['limit'], G['limit']); fl = S['limit']['fish'].flatten(0, 1); bl = fl[:, 0] < -5; row = {}; print(f'{label} ({sum(p.numel() for p in net.parameters()):,} numbers)')
        for n in names[3:]: log = []; m = run(net, S[n], G[n], log if n in ('test', 'open') else None); row[n] = [score(m[:, k], S[n], peaks(lm[:, k], fl)[0][bl]) for k in range(NP)]; print(f'   {n:9s} found after each ping', [round(q[0]) for q in row[n]], f'| false alarms {row[n][-1][1]:.0f}% | pinpointed to {row[n][-1][2]:.0f} cm', flush=True); (torch.save(torch.stack([torch.cat(log[k::NP]) for k in range(NP)], 1), f'results/crew_{kind}_{n}_pings.pt') if log else None)
        O[label] = row; json.dump(O, open('results/results_crew.json', 'w'), indent=1)
    print('DONE')
