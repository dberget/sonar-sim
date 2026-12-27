import math, sys, torch, dpca_closure_tracker as D
Z = torch.load(sys.argv[1] if len(sys.argv) > 1 else 'rough_dev.pt'); dt = .45 * 2e-3 / (2800 * 2 ** .5); C = 1480.; s2m = .5 * C * dt * 1e3; P = 16
def peaks(score, l0, K):
    pk = (score[:, 1:-1] > score[:, :-2]) & (score[:, 1:-1] >= score[:, 2:]); v = torch.where(pk, score[:, 1:-1], torch.full_like(score[:, 1:-1], -1)); val, i = v.topk(K, -1); a, b, c = (score.gather(1, i + k) for k in (0, 1, 2))
    return (i + 1 + (.5 * (a - c) / (a - 2 * b + c).clamp(max=-1e-9)).clamp(-.5, .5) - l0) * s2m, val.clamp(min=0)
def look(S, l0, mm): p = (mm / s2m + l0).clamp(0, S.shape[-1] - 1.01); i = p.floor().long(); w = p - i; return S[i] * (1 - w) + S[i + 1] * w
def track(z, top, yi, score='split', wi=1., w2=1.25, w3=1., K=7, temp=12., twist=1.2):
    t0 = int(2 * (top - 40 - 30) * 2e-3 / C / dt); g = z[..., t0:t0 + 1000]; S = []
    for j in (1, 2, 3):
        l, cf, sc, _ = D._edge_correlation_surfaces(g[:-j, j:], g[j:, :4 - j], dt, C, 45e3, 75e3, 34. * min(j, 2), twist if j < 3 else 0.); S.append((sc if score == 'split' else cf.real.clamp(min=0), int(-l[0])))
    c1, v1 = peaks(S[0][0], S[0][1], K); sen = (yi[1:] - yi[:-1]) * 2; sd = 2.4 * 2 * 2 ** .5; un = temp * v1 - wi * (c1 - sen[:, None]) ** 2 / (2 * sd ** 2)
    if w3 == 0:
        cost = un[0]; bk = []
        for p in range(1, P - 1): t = cost[:, None] + temp * w2 * look(S[1][0][p - 1], S[1][1], c1[p - 1][:, None] + c1[p][None]) + un[p][None]; cost, k = t.max(0); bk.append(k)
        q = [cost.argmax().item()]
        for k in reversed(bk): q.append(k[q[-1]].item())
        q = q[::-1]
    else:  # remember the last two choices so three-ping jumps can be checked as well
        cost = un[0][:, None] + un[1][None] + temp * w2 * look(S[1][0][0], S[1][1], c1[0][:, None] + c1[1][None]); bk = []
        for p in range(2, P - 1):
            two = temp * w2 * look(S[1][0][p - 1], S[1][1], c1[p - 1][:, None] + c1[p][None]); three = temp * w3 * look(S[2][0][p - 2], S[2][1], c1[p - 2][:, None, None] + c1[p - 1][None, :, None] + c1[p][None, None]); t = cost[..., None] + two[None] + three + un[p][None, None]; cost, k = t.max(0); bk.append(k)
        b, a = divmod(cost.argmax().item(), K); q = [a, b]
        for k in reversed(bk): q.append(k[q[-1], q[-2]].item())
        q = q[::-1]
    dy = c1[torch.arange(P - 1), torch.tensor(q)]; A = torch.zeros(P - 1, P); r = torch.arange(P - 1); A[r, r + 1] = 1; A[r, r] = -1
    y = torch.linalg.lstsq(torch.cat([A / .3, torch.eye(P) / 4.8]), torch.cat([dy / .3, yi * 2 / 4.8])[:, None]).solution[:, 0]; return y
def run(name, **k):
    a = []
    for z, yt, yi, top, *_ in Z: y = track(z, top, yi, **k); e = (y[1:] - y[:-1]) - (yt[1:] - yt[:-1]) * 2; a.append((e.pow(2).mean().sqrt().item(), (e.abs() > 4).float().mean().item()))
    a = torch.tensor(a); print(f'{name:60s} median {a[:, 0].median():5.2f}   passes 2.5 mm: {int((a[:, 0] < 2.5).sum()):2d}/{len(a)}   bad steps {a[:, 1].mean() * 100:4.1f}%', flush=True)
if __name__ == '__main__':
    if len(sys.argv) > 2: run('FINAL', score='split', wi=1., w2=1.25, w3=1.)
    else:
        for sc in ('full', 'split'):
            for wi in (0., 1.):
                for w3 in (0., 1.): run(f'{sc} band score, sensor {wi:.0f}, three-ping check {w3:.0f}', score=sc, wi=wi, w3=w3)
        for t in (6., 25.): run(f'split, sensor 1, three-ping 1, echo trust {t:.0f}', temp=t)
        run('split, sensor 1, three-ping 1, no twist search', twist=0.); run('split, sensor 1, three-ping 1, 11 candidates', K=11)
