import math, os, sys, itertools, torch
NSC = 24; BASE = 300
src = open('decide.py').read(); exec(src[:src.index("R = {}; T = {}")].replace("'--quick' in sys.argv", "True"))
if not os.path.exists('rough_dev.pt'):
    Z = []
    for s in range(BASE, BASE + NSC):
        g = torch.Generator().manual_seed(9000 + s); rn = lambda k=P: torch.randn(k, generator=g).to(dev)
        yt = 44 + (4 * rn()).clamp(-8, 8); xt = 128 + (torch.arange(P, device=dev) - 7.5) * 4.5 + .4 * rn() + 1.5 * rn(); yaw = 2 * rn() * math.pi / 180; yi = yt + 2.4 * rn(); xi = xt + .8 * rn()
        c, rho, fp, top, ce = scene(s, 0, True)
        with torch.no_grad(): raw = sim.forward(c.expand(P, -1, -1), rho.expand(P, -1, -1), pulse[None, None].repeat(P, 1, 1), torch.stack([yt, xt], -1)[:, None], torch.stack([yt[:, None] + OFF * torch.sin(yaw)[:, None], xt[:, None] + OFF], -1), use_checkpoint=False)
        d, _ = afe(raw); z = torch.stack([matched_filter_analytic(d[p], pulse) for p in range(P)]); z[..., :330] = 0; Z.append((z.cpu(), yt.cpu(), yi.cpu(), top, xt.cpu(), xi.cpu()))
    torch.save(Z, 'rough_dev.pt')
Z = torch.load('rough_dev.pt'); U = sim.dt * 1480 / 2 / DX; CYC = U / (60e3 * sim.dt); N = 8192; lag = torch.arange(-260, 261)  # U: cells of height per sample of lag; CYC: one cycle in cells
def corr(z, top, j):  # ping p against p+j on receivers that overlap
    t0 = int(2 * (top - 40 - 30) * DX / 1480 / sim.dt); w = torch.zeros(n); w[t0:min(n, t0 + 1000)] = 1; a, b = z[:-j, j:] * w, z[j:, :M - j] * w
    C = torch.fft.ifft((torch.fft.fft(a, N) * torch.fft.fft(b, N).conj()), N)[..., lag % N]; return C / ((a.abs() ** 2).sum(-1) * (b.abs() ** 2).sum(-1)).sqrt()[..., None]
def cands(C, how, K=5):  # candidate height steps (cells) and how well each fits
    S = C.sum(1) / C.shape[1] if how == 'sum' else None; f = S.real if how == 'sum' else C.real.amax(1); pk = (f[:, 1:-1] > f[:, :-2]) & (f[:, 1:-1] > f[:, 2:]); v = torch.where(pk, f[:, 1:-1], torch.full_like(f[:, 1:-1], -9)); val, i = v.topk(K, -1)
    a, b, c_ = (f.gather(1, i + k) for k in (0, 1, 2)); return (lag[i + 1] + (.5 * (a - c_) / (a - 2 * b + c_)).clamp(-1, 1)) * U, val
def viterbi(c1, v1, c2, v2, yi, wi):  # choose one candidate per step so neighbouring steps also explain the two-ping jump and stay near the motion sensor
    K = c1.shape[1]; di = yi[1:] - yi[:-1]; un = -v1 * 60 + wi * (c1 - di[:, None]) ** 2 / (2 * (2.4 * 2 ** .5) ** 2); cost = un[0]; bk = []
    for p in range(1, P - 1):
        s = c1[p - 1][:, None] + c1[p][None]; m = ((s[..., None] - c2[p - 1]) ** 2 / (2 * .4 ** 2)).clamp(max=12) - v2[p - 1] * 30; t = cost[:, None] + m.min(-1).values + un[p][None]; cost, k = t.min(0); bk.append(k)
    q = [cost.argmin().item()]
    for k in reversed(bk): q.append(k[q[-1]].item())
    return c1[torch.arange(P - 1), torch.tensor(q[::-1])]
def fuse(dy, yi):
    A = torch.zeros(P - 1, P); r = torch.arange(P - 1); A[r, r + 1] = 1; A[r, r] = -1; y = torch.linalg.lstsq(torch.cat([A / .15, torch.eye(P) / 2.4]), torch.cat([dy / .15, yi / 2.4])[:, None]).solution[:, 0]; return y[1:] - y[:-1]
res = {}
for z, yt, yi, top, xt, xi in Z:
    tr = yt[1:] - yt[:-1]; C1, C2 = corr(z, top, 1), corr(z, top, 2); E = {'motion sensor only': yi[1:] - yi[:-1]}; S = C1.sum(1); k = S.abs().argmax(1); l = lag[k] - torch.angle(S.gather(1, k[:, None]))[:, 0] / (2 * math.pi * 60e3 * sim.dt); E['as tested (strongest blob)'] = fuse(l * U, yi)
    for how in ('sum', 'best pair'):
        c1, v1 = cands(C1, how); E[f'highest peak, {how}'] = fuse(c1[:, 0], yi); c2, v2 = cands(C2, how, 8)
        for wi in (0., 1.): E[f'two-ping check, {how}, sensor weight {wi:.0f}'] = fuse(viterbi(c1, v1, c2, v2, yi, wi), yi)
        E[f'(best possible pick from candidates, {how})'] = c1.gather(1, (c1 - tr[:, None]).abs().argmin(1, keepdim=True))[:, 0]
    for k_, v in E.items(): e = (v - tr) * 2; res.setdefault(k_, []).append((e.pow(2).mean().sqrt().item(), (e.abs() > 4).float().mean().item()))
print(f'{NSC} rough-boat scenes, mm error per ping step')
for k_, v in res.items(): a = torch.tensor(v); print(f'{k_:52s} median {a[:, 0].median():5.2f}   passes 2.5 mm: {int((a[:, 0] < 2.5).sum()):2d}/{NSC}   bad steps {a[:, 1].mean() * 100:4.1f}%')
