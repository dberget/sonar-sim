"""Slow half of the Brush X-ray: makes xray.py's piles once and saves each ingredient's picture by itself, ping by ping (still scene, weeds, hovering bass, cruising bass, hiss). They add, so any mix and any software can then be tried in seconds.
Usage: python xgen.py <piles> <out folder>"""
import math, os, sys, time
import torch, xray as X, garmin as M, drift
from hdr import D, pi
BOATS = {'still': 'dead still', 'slow': 'slow drift, 1 cm/s', 'drift': 'drift, 5 cm/s'}
def beams(Y, pos, t0, R, batch=1500):  # xray.look's focusing, keeping every ping -> [ingredient, spot, ping]
    q, e = torch.meshgrid(torch.arange(R - 1.9, R + 1.9, .02, dtype=D), X.ELS, indexing='ij'); s = q.shape; q, e = q.reshape(-1), e.reshape(-1); p = torch.stack([0 * q, M.OY + q * torch.cos(torch.deg2rad(e)), M.OZ + q * torch.sin(torch.deg2rad(e))], 1).to(X.dev); want = X.c / (4 * X.PITCH * torch.sin(torch.deg2rad((45 - e).clamp(min=20.)))); fs = torch.tensor(X.U['f'], dtype=D); bd = (want[:, None] - fs[None]).abs().argmin(1).to(X.dev); nv, n, _, nb, nt = Y.shape; v = torch.zeros(nv, len(p), X.NP, dtype=X.CC, device=X.dev)
    for k, o in enumerate(pos):
        A_, oo = M.frame(X.U['aim'], o); A_, oo = A_.to(X.dev), oo.to(X.dev); rx = X.U['pos'].to(X.dev) @ A_ + oo
        for j in range(nb):
            ix = (bd == j).nonzero()[:, 0]
            for c0 in range(0, len(ix), batch): ii = ix[c0:c0 + batch]; pp = p[ii]; tau = ((pp - oo).norm(dim=1) + torch.cdist(rx, pp)) / X.c - t0; x = tau * M.FS / M.DEC; i = x.floor().long().clamp(1, nt - 3); f = (x - i).float(); C4 = (-f * (f - 1) * (f - 2) / 6, (f + 1) * (f - 1) * (f - 2) / 2, -(f + 1) * f * (f - 2) / 2, (f + 1) * f * (f - 1) / 6); ie = i[None].expand(nv, -1, -1); v[:, ii, k] = (sum(w[None] * Y[:, :, k, j].gather(2, ie + m) for m, w in zip((-1, 0, 1, 2), C4)) * torch.polar(torch.ones_like(f), (2 * pi * torch.remainder(X.U['f'][j] * tau, 1)).float())[None]).mean(1)
    return v.cpu(), q.reshape(s), e.reshape(s), fs[bd.cpu()]
if __name__ == '__main__':
    torch.set_grad_enabled(False); out = sys.argv[2]; os.makedirs(out, exist_ok=True); t00 = time.time()
    for seed in range(70000, 70000 + int(sys.argv[1])):
        if os.path.exists(f'{out}/{seed}.pt'): continue
        s = X.scene(seed); g = s['g']; R = math.hypot(s['YB'], 3.); t0 = 2 * (R - 2.2) / X.c; nt = int(4.6 * 2 / X.c * M.FS) // M.DEC * M.DEC; fish = {h: X.bass(s['F'], s['L'], s['yaw'], seed, h, s['di']) for h in ('hovering', 'cruising')}; gd = torch.Generator(X.dev).manual_seed(seed); rec = dict(seed=seed, L=s['L'], F=s['F'].tolist(), Rf=math.hypot(s['F'][1].item() - M.OY, s['F'][2].item() - M.OZ), ef=math.degrees(math.atan2(s['F'][2].item() - M.OZ, s['F'][1].item() - M.OY)), boats={})
        for b, name in BOATS.items():
            pos = drift.path(drift.BOAT[name], g); heard = pos + .04e-3 * torch.randn(X.NP, 4, generator=g, dtype=D) * M.V(1., 1., 1., 0.); ec = lambda q, sc: M.echoes(*q, X.U, pos, t0, nt, sc); er = torch.randn(X.N, len(X.BANDS), 2, generator=g).to(X.dev); er = torch.polar(10 ** (er[..., 0] / 20), math.radians(6) * er[..., 1])[:, None, :, None]; ns = math.sqrt(len(X.BANDS) / 3 * 4 / X.U['watts'])
            Y = torch.stack([ec(s['mud'], False), ec(s['brush'], True), ec(s['weeds'], False), ec(fish['hovering'], True), ec(fish['cruising'], True)]) * er; hs = torch.cat([M.hiss((12, X.NP, len(X.BANDS)), nt, gd) for _ in range(X.N // 12)]) * ns; v, q, e, f = beams(torch.cat([Y, hs[None]]), heard, t0, R); rec['boats'][b] = v; rec.update(q=q, e=e, f=f); del Y, hs
        torch.save(rec, f'{out}/{seed}.tmp'); os.replace(f'{out}/{seed}.tmp', f'{out}/{seed}.pt'); print(seed, f'{time.time() - t00:.0f} s', flush=True)
