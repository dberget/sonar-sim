import re, math, torch
src = open('decide.py').read(); exec(src[:src.index("R = {}; T = {}")].replace("'--quick' in sys.argv", "True"))
Z = []
for s in range(200, 212):
    g = torch.Generator().manual_seed(9000 + s); rn = lambda k=P: torch.randn(k, generator=g).to(dev)
    yt = 42 + 4 * torch.sin(torch.linspace(0, 3.2 * math.pi, P, device=dev) + 6.28 * torch.rand(1, generator=g).item()) + 1.2 * rn(); xt = 128 + (torch.arange(P, device=dev) - 7.5) * 4.5 + .4 * rn(); yi = yt + 2.4 * rn(); xi = xt + .8 * rn()
    c, rho, fp, top, ce = scene(s, 0, s % 2 == 0)
    with torch.no_grad(): raw = sim.forward(c.expand(P, -1, -1), rho.expand(P, -1, -1), pulse[None, None].repeat(P, 1, 1), torch.stack([yt, xt], -1)[:, None], torch.stack([yt[:, None].expand(-1, M), xt[:, None] + OFF], -1), use_checkpoint=False)
    d, _ = afe(raw); z = torch.stack([matched_filter_analytic(d[p], pulse) for p in range(P)]); z[..., :330] = 0; Z.append((z.cpu(), yt.cpu(), yi.cpu(), top))
torch.save(Z, 'track_dev.pt'); cyc = 1 / (60e3 * sim.dt); mm = sim.dt * 1480 / 2 * 1e3
def lags(z, yi, top, sig, pre=25, W=900):
    t0 = int(2 * (top - 40 - pre) * DX / 1480 / sim.dt); w = torch.zeros(n); w[t0:min(n, t0 + W)] = 1; a, b = z[:-1, 1:] * w, z[1:, :-1] * w; N = 8192
    X = torch.fft.ifft((torch.fft.fft(a, N) * torch.fft.fft(b, N).conj()).sum(1), N); lag = torch.arange(-200, 201); C = X[:, lag % N]; e = 2 * (yi[1:] - yi[:-1]) * DX / 1480 / sim.dt
    k = (C.abs() * torch.exp(-.5 * ((lag[None] - e[:, None]) / sig) ** 2)).argmax(1); ph = torch.angle(C.gather(1, k[:, None]))[:, 0]
    return lag[k] - ph / (2 * math.pi * 60e3 * sim.dt), C.gather(1, k[:, None])[:, 0].abs() / ((a.abs() ** 2).sum((1, 2)) * (b.abs() ** 2).sum((1, 2))).sqrt()
def blend(l, q, yi, robust):
    A = torch.zeros(P - 1, P); A[range(P - 1), range(1, P)] = 1; A[range(P - 1), range(P - 1)] = -1; dy = l * sim.dt * 1480 / 2 / DX; w = torch.full((P - 1,), 1 / .15); wi = 1 / 2.4; c2 = cyc * sim.dt * 1480 / 2 / DX
    for it in range(30 if robust else 1):
        y = torch.linalg.lstsq(torch.cat([A * w[:, None], torch.eye(P) * wi]), torch.cat([dy * w, yi * wi])[:, None]).solution[:, 0]
        if robust: w = 1 / (.15 ** 2 + (A @ y - dy) ** 2 * 1.).sqrt().clamp(max=1e9) ** 1; 
    return y
for sig in (45, 90, 1e9):
    E = []; G = {0: [], 1: []}
    for z, yt, yi, top in Z:
        l, q = lags(z, yi, top, sig); e = l * mm - (yt[1:] - yt[:-1]) * 2; E.append(e)
        for r in G: y = blend(l, q, yi, r); G[r].append(((y[1:] - y[:-1]) - (yt[1:] - yt[:-1])).pow(2).mean().sqrt().item() * 2)
    E = torch.cat(E); print('sensor weight', sig, '| raw: median %.2f mm, within 2.5 mm %.0f%%, near a whole cycle off %.0f%%' % (E.abs().median(), (E.abs() < 2.5).float().mean() * 100, ((E.abs() - cyc * mm).abs() < 2.5).float().mean() * 100), '| blended rms', {k: round(torch.tensor(v).median().item(), 2) for k, v in G.items()}, 'quality median %.2f' % q.median(), flush=True)
    print('   worst steps', [round(v, 1) for v in E[E.abs() > 2.5].tolist()][:24])
