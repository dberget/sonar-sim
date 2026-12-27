"""Fast half of the Brush X-ray: mixes xgen.py's saved ingredients and tries software on them. 'steady' = work out the boat's leftover wobble from the bright still scene itself, ping by ping, and take it out.
Usage: python xtry.py <folder> [piles]"""
import glob, math, sys, torch
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; CC = torch.complex64; NP = 32; PL = {'brush': [0, 1, 5], 'brush + weeds': [0, 1, 2, 5]}
def poly(n, d): return torch.linalg.qr(torch.stack([torch.linspace(-1, 1, n) ** q for q in range(d + 1)], 1))[0].to(CC).to(dev)
def fit(v, B): return (v @ B) @ B.T
def steady(v, f, e, rounds=4, deg=2):  # v [spot, ping]. Solves in-out, up-down and a common phase for each ping against the smooth scene
    k = 4 * math.pi * f.to(dev).float() / 1480; a = torch.deg2rad(e.reshape(-1)).to(dev).float(); G = torch.stack([k * torch.cos(a), k * torch.sin(a), torch.ones_like(k)], 1); B = poly(NP, deg); tot = torch.zeros(NP, 3, device=dev); use = v.abs().pow(2).mean(1); use = use > torch.quantile(use, .6)
    for _ in range(rounds):
        r = fit(v, B); x = (v * r.conj())[use]; w = x.abs() / (x.abs().mean() + 1e-30); ph = torch.angle(x); g = G[use]
        for q in range(NP): A = (g * w[:, q:q + 1]).T @ g + torch.eye(3, device=dev) * 1e-3 * w[:, q].sum() * (g ** 2).mean(0); s = torch.linalg.solve(A, (g * w[:, q:q + 1]).T @ ph[:, q]); v[:, q] = v[:, q] * torch.polar(torch.ones_like(k), -(G @ s)); tot[q] += s
    return v, tot
def moving(v, n, d):  # what a smooth fit in short windows cannot explain
    B = poly(n, d); m = 0.; W = range(0, NP - n + 1, n // 2)
    for a in W: z = v[:, a:a + n]; m = m + (z - fit(z, B)).abs().pow(2).mean(1)
    return m / len(W) * n / (n - d - 1)
SM = lambda m, s: torch.nn.functional.avg_pool2d(m.reshape(1, 1, *s), (5, 3), 1, (2, 1), count_include_pad=False)[0, 0]
SOFT = {'as before (1 s, curve)': (False, 16, 2), 'steadied (1 s, curve)': (True, 16, 2), 'steadied (0.5 s, line)': (True, 8, 1), 'steadied (0.5 s, curve)': (True, 8, 2), 'steadied (2 s, curve)': (True, 32, 2)}
if __name__ == '__main__':
    torch.set_grad_enabled(False); fs = sorted(glob.glob(sys.argv[1] + '/*.pt'))[:int(sys.argv[2]) if len(sys.argv) > 2 else 99]; T = {}
    for path in fs:
        r = torch.load(path); s = r['q'].shape; ok = ((r['q'] - r['Rf']).abs() < .25) & ((r['e'] - r['ef']).abs() < 2.); ok = ok.to(dev)
        for b, v0 in r['boats'].items():
            v0 = v0.to(dev)
            if path == fs[0]: lv = [10 * math.log10(SM(v0[i].abs().pow(2).mean(1), s)[ok].max().item()) for i in range(6)]; mx = [10 * math.log10(v0[i].abs().pow(2).mean(1).max().item()) for i in range(6)]; print(f'{b}: loudness at the bass, dB: mud {lv[0]:.0f}, brush {lv[1]:.0f} (brightest stick {mx[1]:.0f}), weeds {lv[2]:.0f}, hovering bass {lv[3]:.0f}, cruising bass {lv[4]:.0f}, hiss {lv[5]:.0f}', flush=True)
            for pl, ix in PL.items():
                base = v0[ix].sum(0)
                for fishy in (None, 3, 4):
                    v1 = base + (v0[fishy] if fishy else 0); vs, t = steady(v1.clone(), r['f'], r['e'])
                    for nm, (st, n, d) in SOFT.items():
                        v = vs if st else v1; still = SM(v.abs().pow(2).mean(1), s); m = SM(moving(v, n, d), s)
                        for rule, im in (('raw', m), ('share', m / (still + 3e-3 * still.max()))): i = int(im.argmax()); T.setdefault((b, pl, nm, rule), {}).setdefault(path, {})[fishy] = (im.max().item(), im[ok].max().item(), bool(ok.reshape(-1)[i]), 10 * math.log10(m.mean().item() / still.mean().item()))
    print(f'\n{len(fs)} piles. Left over after removing the still scene (dB, no fish) | bass is the brightest mover: hovering, cruising | bass beats the same pile empty: hovering, cruising')
    for (b, pl, nm, rule), D in T.items():
        if rule == 'raw' and nm not in ('as before (1 s, curve)', 'steadied (0.5 s, curve)'): continue
        V = list(D.values()); p = lambda q: 100 * sum(q) / len(V); print(f'{b:6s} {pl:14s} {nm:26s} {rule:6s} {sum(v[None][3] for v in V) / len(V):6.1f} dB | {p(v[3][2] for v in V):4.0f}% {p(v[4][2] for v in V):4.0f}% | {p(v[3][1] > v[None][0] for v in V):4.0f}% {p(v[4][1] > v[None][0] for v in V):4.0f}%')
