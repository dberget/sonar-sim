"""Gemini's attack on the 6-receiver mapper: glassy water (surface = near-perfect, steady mirror) plus imperfect receivers. Same as hard.py with the receivers tilted 30 degrees down."""
import json, math, sys, time, torch, lake3d as L3
from lake3d import *
TA = math.radians(30); CFG = {}; N6 = list(range(M)); SP = .5  # receiver spacing in wavelengths, set per case
def setup(sp):
    global SP; SP = sp; L3.STAVE[:] = torch.arange(M, dtype=D) * LAM * sp; L3.ST[:] = torch.exp(2j * math.pi / LAM * L3.STAVE[:, None] * torch.sin(ELS)[None])
def ping(lake, bx, by, bz, roll, yaw, chop, g, N=36000):
    """Same as lake3d.ping, but the bottom texture is fixed in place, and the surface is one smooth moving shape, not random per echo."""
    half = math.radians(1.6); R = 1.5 + 28 * torch.rand(N, generator=g, dtype=D); phi = (torch.rand(N, generator=g, dtype=D) * 2 - 1) * half
    X, Y = bx + R * torch.sin(phi + yaw), by + R * torch.cos(phi + yaw); q = .006; X, Y = (X / q).round() * q, (Y / q).round() * q; h = torch.sin(X * 12989.8 + Y * 78233.1) * 43758.5; h = h - h.floor(); h2 = torch.sin(X * 39346.1 + Y * 11135.2) * 24634.6; h2 = h2 - h2.floor(); tex = (-2 * torch.log(h.clamp(1e-9, 1))).sqrt() * torch.cos(2 * math.pi * h2)  # texture tied to the place
    Z = lake.surface_of_bottom(X, Y); e = .02; nx, ny = -(lake.surface_of_bottom(X + e, Y) - Z) / e, -(lake.surface_of_bottom(X, Y + e) - Z) / e; Z = Z + .01 * (h - .5) * 3
    dx, dy, dz = X - bx, Y - by, Z - bz; R = (dx ** 2 + dy ** 2).sqrt(); r = (R ** 2 + dz ** 2).sqrt(); graz = ((dx * nx + dy * ny + dz) / r / (1 + nx ** 2 + ny ** 2).sqrt()).clamp(min=0)
    o = torch.argsort(R); el = (dz / R)[o]; bins = ((phi[o] + half) / (2 * half) * 8).long().clamp(0, 7); lit = torch.ones(N, dtype=torch.bool)
    for k in range(8): j = (bins == k).nonzero()[:, 0]; lit[j] = el[j] <= torch.cummin(el[j], 0).values + .01
    vis = torch.zeros(N, dtype=torch.bool); vis[o] = lit; P = torch.stack([X, Y, Z], 1); A = graz * R.sqrt() * vis * tex
    b0 = torch.tensor([bx, by, bz], dtype=D); v = P - b0; hr = (v[:, 0] ** 2 + v[:, 1] ** 2).sqrt(); az = torch.atan2(v[:, 0], v[:, 1]) - yaw; S = L3.STAVE; up = torch.stack([torch.zeros(M, dtype=D), S * math.sin(roll - TA), S * math.cos(roll - TA)], 1)
    down = CFG['baffle']; beam = lambda el: torch.sinc(SZ / 3 / LAM * torch.sin(az)) ** 2 * torch.exp(-((el + roll - TILT) / math.radians(38)) ** 2) * (torch.where(el + roll < 0, down, 1.))
    out = torch.zeros(M, NR, dtype=Cx); rt = (v ** 2).sum(1).sqrt(); rs = CFG['mirror']; t = bx; frac = bz / (bz + Z); sx_, sy_ = bx + (X - bx) * frac, by + (Y - by) * frac  # where the bounce touches the surface
    eta = (chop or 0) * (torch.sin(2 * math.pi * (sx_ * .6 + sy_ * .35) - 3.3 * t) + .5 * torch.sin(2 * math.pi * (sx_ * .9 - sy_ * 1.3) - 5. * t)); rough = CFG.get('rough', 0.) * torch.randn(N, generator=g, dtype=D)
    Pm = P.clone(); Pm[:, 2] = -Z + 2 * (eta + rough); leg = lambda m, off: ((Pm if m else P) - b0 - off).pow(2).sum(1).sqrt(); ang = lambda m: torch.atan2((Pm if m else P)[:, 2] - bz, hr); zero = torch.zeros(3, dtype=D)
    for tu, ru, w in ((0, 0, 1.), (0, 1, rs), (1, 0, rs), (1, 1, rs * rs)):
        if w == 0: continue
        L1 = leg(tu, zero); a0 = A * w * (beam(ang(tu)) * beam(ang(ru))).sqrt() / (L1 * rt)
        for m in range(M):
            Lp = L1 + leg(ru, up[m]); tt = Lp / c * FS; k = tt.floor().long(); fr = tt - k; ph = a0 * torch.exp(-2j * math.pi * F0 / c * Lp)
            for qq in range(-3, 5): i = k + qq; ok = (i >= 0) & (i < NR); x = fr - qq; out[m].index_add_(0, i[ok], (ph * torch.sinc(x * BW / FS) * torch.cos(math.pi * x / 9).clamp(min=0) ** 2)[ok])
    gg = G(int(lake.h[0][0] * 1e4)); u = lambda: torch.rand(M, generator=gg, dtype=D) * 2 - 1; out = out * (10 ** (CFG['gain'] * u() / 20) * torch.exp(1j * math.pi / 180 * CFG['phase'] * u()))[:, None]
    if CFG['cross']: X_ = torch.eye(M, dtype=Cx) + CFG['cross'] * torch.exp(torch.tensor(1j * math.radians(55.))) * (torch.diag(torch.ones(M - 1), 1) + torch.diag(torch.ones(M - 1), -1)).to(Cx); out = X_ @ out
    return out
def mono(z, n):  # beam picks the rough direction; phase between the top and bottom halves refines it
    R = sm(z[:n, None] * z[None, :n].conj()).permute(2, 0, 1); w = torch.hamming_window(n, periodic=False, dtype=D) if n > 4 else torch.ones(n, dtype=D); S = L3.ST[:n] * w[:, None]; P = torch.einsum('ma,tmn,na->ta', S.conj(), R, S).real; Pd = P.masked_fill(ELS < math.radians(2), 0); k = Pd.argmax(-1); s0 = torch.sin(ELS[k])
    h = n // 2; A_, B_ = S[:h, k], S[n - h:n, k]; x = torch.einsum('mt,tmn,nt->t', A_.conj(), R[:, :h, n - h:n], B_); ph = -torch.angle(x); ds = ph / (2 * math.pi * SP * (n - h)); return torch.asin((s0 + ds).clamp(-.999, .999)), Pd.amax(-1) > 2 * P.median(-1).values
def esprit(z, n, src=2):  # solves for the bottom and its mirror copy at once; averaging sub-arrays keeps copies from cancelling
    R = sm(z[:n, None] * z[None, :n].conj()).permute(2, 0, 1); m = n - 1 if n < 6 else n - 2; J = torch.flip(torch.eye(m, dtype=Cx), [0]); Rs = sum(R[:, i:i + m, i:i + m] for i in range(n - m + 1)); Rs = Rs + J @ Rs.conj() @ J
    lamv, V = torch.linalg.eigh(Rs); E = V[:, :, -src:]; Ph = torch.linalg.lstsq(E[:, :-1], E[:, 1:]).solution; ev = torch.linalg.eigvals(Ph); s = torch.angle(ev) / (2 * math.pi * SP); th = torch.asin(s.clamp(-.999, .999)); A = torch.exp(2j * math.pi * SP * torch.arange(m, dtype=D)[None, :, None] * s[:, None, :]); pw = torch.einsum('tms,tmn,tns->ts', A.conj(), Rs, A).real
    pw = pw.masked_fill(th < math.radians(2), 0); k = pw.argmax(-1, keepdim=True); return th.gather(-1, k)[:, 0], (pw.gather(-1, k)[:, 0] > .15 * lamv[:, -1] * m) & (th.gather(-1, k)[:, 0] > math.radians(2))
old = L3.angles
def angles(z, how):
    if how[0] == 'phase' : 
        r = old(z, how); return (torch.asin((torch.sin(r[0]) * .5 / SP).clamp(-.999, .999)), r[1]) if SP != .5 else r
    return mono(z, how[2]) if how[1] == 'mono' else esprit(z, how[2]) if how[1] == 'esprit' else old(z, how)
L3.ping, L3.angles = ping, angles
L3.METHODS.clear(); L3.METHODS.update({'2 receivers, phase': ('phase', [0, 1]), '3 receivers, phase': ('phase', [0, 1, 4]), '4 receivers, beam+phase': ('beam', 'mono', 4), '6 receivers, adaptive': ('beam', 'mvdr'), '6 receivers, beam+phase': ('beam', 'mono', 6), '6 receivers, ESPRIT': ('beam', 'esprit', 6)})
P0 = dict(mirror=0., baffle=1., gain=0., phase=0., cross=0.); BAD = dict(gain=1.5, phase=8., cross=.126); CAL = dict(gain=.3, phase=2., cross=.1)
CASES = {'no bounce, perfect receivers': (P0, None, 0.), 'glassy mirror, perfect receivers': (P0 | dict(mirror=-.98), None, .5), 'glassy mirror, upward sound blocked 15 dB': (P0 | dict(mirror=-.98, baffle=.032), None, .5), 'glassy mirror, uncalibrated receivers': (P0 | BAD | dict(mirror=-.98), None, .5), 'glassy mirror, calibrated receivers': (P0 | CAL | dict(mirror=-.98), None, .5), '10 cm waves, uncalibrated receivers': (P0 | BAD | dict(mirror=-.98), .1, 3.), 'all of it, upward sound blocked 15 dB, calibrated': (P0 | CAL | dict(mirror=-.98, baffle=.032), .1, 3.)}
if __name__ == '__main__':
    O = {}; t0 = time.time(); q = '--quick' in sys.argv; seeds = [901] if q else range(40, 46); L3.Q = q
    for k, (cfg, chop, ra) in list(CASES.items())[:3 if q else None]:
        CFG.clear(); CFG.update(cfg); O[k] = L3.table([L3.one_pass(s, 4., 'hump', chop, 1., ra, .1) for s in seeds]); print('==', k, round(time.time() - t0), 's', flush=True); [print('  ', m, v, flush=True) for m, v in O[k].items()]; json.dump(O, open('results_hard.json', 'w'), indent=1)
    print('DONE')
