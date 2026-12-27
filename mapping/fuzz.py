"""Random scenes thrown at the simulator; each must obey rules real sound obeys."""
import math, random, sys, torch
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from elastic import ElasticFDTD2D
dev = get_device(); N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
W = {}
def rec(k, v, seed): W.setdefault(k, []).append((v, seed))
rel = lambda a, b: ((a - b).norm() / (b.norm() + 1e-20)).item()
for s in range(N):
    random.seed(s); torch.manual_seed(s); n = 96; T = 700; U = random.uniform
    sim = AcousticFDTD2D(h=n, w=n, c_max=4400., n_pml=16, device=dev)
    c = torch.full((1, n, n), U(1410, 1510), device=dev); rho = torch.full((1, n, n), 1000., device=dev); solid = torch.zeros_like(c)
    yy, xx = torch.meshgrid(torch.arange(n, device=dev), torch.arange(n, device=dev), indexing='ij')
    for _ in range(random.randint(1, 8)):
        m = ((yy - random.randint(0, n)) ** 2 + (xx - random.randint(0, n)) ** 2) < U(1, 15) ** 2
        k = random.choice(['brass', 'rock', 'air', 'soft'])
        cc, rr = dict(brass=(4400, 8500), rock=(2600, 2400), air=(343, 1.2), soft=(1400, 950))[k]
        c[0][m] = cc; rho[0][m] = rr
    p = ricker_or_chirp(T, sim.dt, f0=U(25e3, 60e3), device=dev)[None, None]
    pt = lambda: torch.tensor([[U(20, 75), U(20, 75)]], device=dev); A, B = pt(), pt()
    with torch.no_grad():
        f = lambda w, a, b, **k: sim.forward(c, rho, w, a, b, use_checkpoint=False, **k)
        ab, e1 = f(p, A, B, record_energy=True); ba = f(p, B, A)
        rec('blew up (NaN or huge)', float(not torch.isfinite(ab).all() or ab.abs().max() > 1e3), s)
        # reciprocity holds for a volume source, so undo the engine's pressure injection: scale by bulk modulus at each end
        K = rho * c * c
        def Kat(q):
            i, w = sim._bilinear_stencil(q, 1, n); return i, w
        same = all(torch.allclose(K.view(1, -1).gather(1, i), K.view(1, -1).gather(1, j)) for i, j in zip(Kat(A)[0], Kat(B)[0]))
        if same: rec('swap speaker and microphone', rel(ab, ba), s)
        rec('twice the ping, twice the echo', rel(f(2 * p, A, B), 2 * ab), s)
        q = torch.roll(p, 60, -1); rec('two pings add up', rel(f(p + q, A, B), ab + f(q, A, B)), s)
        rec('late ping, late echo', rel(f(torch.cat([torch.zeros_like(p[..., :50]), p[..., :-50]], -1), A, B)[..., 50:], ab[..., :-50]), s)
        el = ElasticFDTD2D(h=n, w=n, c_p_max=4400., n_pml=16, device=dev); ai, bi = A.round(), B.round()
        rec('fluid and elastic solvers agree', rel(el.forward(c, solid, rho, p, ai, bi), f(p, ai, bi)), s)
    if s < 40:  # gradient vs brute force, along a random direction
        x = p.clone().requires_grad_(True); d = torch.randn_like(p) * p.abs().max()
        L = lambda w: sim.forward(c, rho, w, A, B, chunk_size=50).pow(2).sum()
        L(x).backward(); g = (x.grad * d).sum().item(); h = .05
        with torch.no_grad(): fd = ((L(p + h * d) - L(p - h * d)) / (2 * h)).item()
        rec('gradient matches brute force', abs(g - fd) / (abs(fd) + 1e-20), s)
print(f'{N} random scenes'); 
for k, v in W.items():
    x = sorted(a for a, _ in v); w = max(v); print(f'{k:34s} n={len(x):4d} typical {x[len(x)//2]:.1e}  worst {w[0]:.1e} (seed {w[1]})')
# grid refinement: echo off a disc, band-limited ping, source/receiver on cell centres of every grid
def echo(k, f0, f1, dist):
    n = 192 * k; sim = AcousticFDTD2D(h=n, w=n, dx=2e-3 / k, c_max=2800., n_pml=24 * k, device=dev); T = int((2 * dist + 60) / .1685 + 300) * k
    ax = (torch.arange(n, device=dev) + .5) / k; yy, xx = torch.meshgrid(ax, ax, indexing='ij')
    soft = ((8.0 - ((yy - 40 - dist) ** 2 + (xx - 96) ** 2).sqrt()) * k + .5).clamp(0, 1)[None]  # anti-aliased edge
    c = 1480 + soft * 720; rho = 1000 + soft * 900; g = lambda y, x: torch.tensor([[y * k - .5, x * k - .5]], device=dev)
    w = ricker_or_chirp(T, sim.dt, f0, f1, 55e-6, dev)[None, None]; a, b = g(40.5, 90.5), g(40.5, 100.5)
    with torch.no_grad(): r = sim.forward(c, rho, w, a, b, use_checkpoint=False) - sim.forward(torch.full_like(c, 1480.), torch.full_like(rho, 1000.), w, a, b, use_checkpoint=False)
    r = r[0, 0, ::k].cpu(); return r / r.norm()
for band, f0, f1 in (('45-75 kHz', 45e3, 75e3), ('80-180 kHz', 80e3, 180e3)):
    for dist in (40, 100):
        o = [echo(k, f0, f1, dist) for k in (1, 2, 4)]; lags = range(-60, 61)
        best = lambda a, b: max(((torch.roll(a, l) * b).sum().item(), l) for l in lags)
        (m1, l1), (m2, l2) = best(o[0], o[2]), best(o[1], o[2])
        print(f'{band}, target {dist*2} mm away: 2 mm grid matches 0.5 mm grid {m1:.3f} once shifted {l1} samples | 1 mm grid {m2:.3f}, shift {l2}')
