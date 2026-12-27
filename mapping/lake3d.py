"""Full-size 3D lake: a boat passes once, pings sideways at 450 kHz, and each sensor design maps the bottom from the same scene.
Coherent point scatterers (exact path lengths, spreading, beam shapes, speckle, shadows, surface bounce). Checks what a design can do, not real transducers."""
import json, math, sys, time, torch, torch.nn.functional as F
torch.set_num_threads(4); D = torch.float64; Cx = torch.complex128
Q = '--quick' in sys.argv; c, F0, BW, FS = 1480., 450e3, 60e3, 120e3; LAM = c / F0; NR = int(2 * 32 / c * FS); SZ = .45; M = 6; TILT = math.radians(30)
STAVE = torch.arange(M, dtype=D) * LAM / 2; G = lambda s: torch.Generator().manual_seed(s); DPOS = .5
class Lake:
    def __init__(s, seed, depth, kind):
        g = G(seed); u = lambda a, b: a + (b - a) * torch.rand(1, generator=g, dtype=D).item(); s.depth = depth
        s.h = [(u(2, 28), u(5, 22), u(1.5, 4), u(.12, .35) * depth) for _ in range(3)]; s.ledge = (u(9, 16), u(.15, .3) * depth if kind == 'ledge' else 0., u(-.15, .15)); s.sl = u(-.02, .02)
        s.b = [(u(0, 30), u(4, 23), u(.2, .5)) for _ in range(8)]; s.w = [(u(0, 30), u(5, 22), u(.8, 2), u(.4, 1.2)) for _ in range(3)]
    def bottom(s, x, y):  # smooth depth below the surface, what a contour map should show
        z = s.depth + s.sl * y + s.ledge[1] * torch.sigmoid((y - s.ledge[0] - s.ledge[2] * x) / .35)
        for a, b, r, t in s.h: z = z - t * torch.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * r * r))
        return z
    def surface_of_bottom(s, x, y):
        z = s.bottom(x, y)
        for a, b, r in s.b: z = z - (r * r - (x - a) ** 2 - (y - b) ** 2).clamp(min=0).sqrt()
        return z
def ping(lake, bx, by, bz, roll, yaw, chop, g, N=36000):
    R = 1.5 + 28 * torch.rand(N, generator=g, dtype=D); half = math.radians(1.6); phi = (torch.rand(N, generator=g, dtype=D) * 2 - 1) * half  # strip lit by the 1.1 degree beam
    X, Y = bx + R * torch.sin(phi + yaw), by + R * torch.cos(phi + yaw); Z = lake.surface_of_bottom(X, Y); e = .02
    nx, ny = -(lake.surface_of_bottom(X + e, Y) - Z) / e, -(lake.surface_of_bottom(X, Y + e) - Z) / e; Z = Z + .01 * torch.randn(N, generator=g, dtype=D)
    dx, dy, dz = X - bx, Y - by, Z - bz; r = (dx ** 2 + dy ** 2 + dz ** 2).sqrt(); graz = ((-dx * -nx - dy * -ny + dz) / r / (1 + nx ** 2 + ny ** 2).sqrt()).clamp(min=0)
    o = torch.argsort(R); el = (dz / R)[o]; bins = ((phi[o] + half) / (2 * half) * 8).long().clamp(0, 7); lit = torch.ones(N, dtype=torch.bool)  # shadows: steepest ray so far in each thin azimuth strip
    for k in range(8): j = (bins == k).nonzero()[:, 0]; lit[j] = el[j] <= torch.cummin(el[j], 0).values + .01
    vis = torch.zeros(N, dtype=torch.bool); vis[o] = lit
    amp = graz * R.sqrt() * vis * torch.randn(N, generator=g, dtype=D); P = [torch.stack([X, Y, Z], 1)]; A = [amp]
    for a, b, rad, ht in lake.w:  # weeds: weak scatterers standing off the bottom
        if abs(a - bx) < rad + 1: k = 500; px, py = a + rad * (torch.rand(k, generator=g, dtype=D) * 2 - 1), b + rad * (torch.rand(k, generator=g, dtype=D) * 2 - 1); P.append(torch.stack([px, py, lake.bottom(px, py) - ht * torch.rand(k, generator=g, dtype=D)], 1)); A.append(.35 * torch.randn(k, generator=g, dtype=D) * 3)
    P, A = torch.cat(P), torch.cat(A); v = P - torch.tensor([bx, by, bz], dtype=D); hr = (v[:, 0] ** 2 + v[:, 1] ** 2).sqrt()
    az = torch.atan2(v[:, 0], v[:, 1]) - yaw; up = torch.stack([torch.zeros(M, dtype=D), STAVE * math.sin(roll), STAVE * math.cos(roll)], 1)  # staves hang downward, tilted by roll
    beam = lambda el: torch.sinc(SZ / 3 / LAM * torch.sin(az)) ** 2 * torch.exp(-((el + roll - TILT) / math.radians(38)) ** 2)
    out = torch.zeros(M, NR, dtype=Cx); rt = (v ** 2).sum(1).sqrt()
    paths = [(0, 0, 1.)] + ([(0, 1, -.6), (1, 0, -.6), (1, 1, .36)] if chop is not None else [])
    for tx_up, rx_up, w in paths:  # each leg goes straight, or off the (choppy) surface
        wob = (chop or 0) * torch.randn(len(P), generator=g, dtype=D); Pi = P.clone(); Pi[:, 2] = -P[:, 2] + 2 * wob; leg = lambda q, off: ((Pi if q else P) - torch.tensor([bx, by, bz], dtype=D) - off).pow(2).sum(1).sqrt()
        ang = lambda q: torch.atan2((Pi if q else P)[:, 2] - bz, hr); L1 = leg(tx_up, torch.zeros(3, dtype=D)); a0 = A * w * (beam(ang(tx_up)) * beam(ang(rx_up))).sqrt() / (L1 * rt)
        for m in range(M):
            L = L1 + leg(rx_up, up[m]); t = L / c * FS; k = t.floor().long(); fr = t - k; ph = a0 * torch.exp(-2j * math.pi * F0 / c * L)
            for q in range(-3, 5): i = k + q; ok = (i >= 0) & (i < NR); x = fr - q; out[m].index_add_(0, i[ok], (ph * torch.sinc(x * BW / FS) * torch.cos(math.pi * x / 9).clamp(min=0) ** 2)[ok])
    return out
ELS = torch.deg2rad(torch.arange(-70., 89., 1.5, dtype=D)); ST = torch.exp(-2j * math.pi / LAM * -STAVE[:, None] * torch.sin(ELS)[None])  # deeper stave hears a lower echo sooner
TI = torch.arange(260, NR - 20, 6); win = torch.hann_window(27, dtype=D)[None, None]; sm = lambda v: torch.complex(F.conv1d(v.real.reshape(-1, 1, NR), win, padding=13), F.conv1d(v.imag.reshape(-1, 1, NR), win, padding=13)).reshape(v.shape)[..., TI]
def angles(z, how):  # elevation angle of the bottom at each range, plus a keep mask
    if how[0] == 'phase':
        rows = how[1]; pr = lambda a, b: sm(z[a] * z[b].conj()); pw = lambda a: sm(z[a].abs() ** 2 + 0j).real; s = -torch.angle(pr(0, rows[1])) / (math.pi * rows[1]); f = rows[-1]
        if len(rows) == 3: w = math.pi * f; p = torch.angle(pr(0, f)); s = (-p + 2 * math.pi * torch.round((s * w + p) / (2 * math.pi))) / w
        return torch.asin(s.clamp(-1, 1)), (pr(0, f).abs() / (pw(0) * pw(f)).sqrt().clamp(min=1e-30) > .75) & (s.abs() < 1)
    R = sm(z[:, None] * z[None].conj()).permute(2, 0, 1)
    if how[1] == 'plain': P = torch.einsum('ma,tmn,na->ta', ST.conj(), R, ST).real
    else: tr = R.diagonal(dim1=-2, dim2=-1).real.mean(-1); P = 1 / torch.einsum('ma,tmn,na->ta', ST.conj(), torch.linalg.inv(R + (.05 * tr + 1e-30)[:, None, None] * torch.eye(M, dtype=D)), ST).real.clamp(min=1e-30)
    Pd = P.masked_fill(ELS < math.radians(2), 0); k = Pd.argmax(-1).clamp(1, len(ELS) - 2); a, b, d = (torch.log(P.gather(-1, (k + j)[:, None])[:, 0]) for j in (-1, 0, 1)); return ELS[k] + (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1) * math.radians(1.5), Pd.amax(-1) > 2 * P.median(-1).values
METHODS = {'2 receivers, phase': ('phase', [0, 1]), '3 receivers, phase': ('phase', [0, 1, 4]), '6 receivers, plain beams': ('beam', 'plain'), '6 receivers, adaptive': ('beam', 'mvdr')}
gx, gy = torch.meshgrid(torch.arange(.25, 30, DPOS, dtype=D), torch.arange(1.25, 25, DPOS, dtype=D), indexing='ij')
def one_pass(seed, depth, kind, chop, speed, roll_amp, roll_err, yaw_rate=0.):
    lake = Lake(seed, depth, kind); g = G(seed + 77); pr = 12.; n = int(30 / speed * pr); step = max(1, n // (24 if Q else 90)); pts = {k: [] for k in METHODS}; bias = roll_err * torch.randn(1, generator=g, dtype=D).item()
    for i in range(0, n, step):
        t = i / pr; bx = speed * t; roll = math.radians(roll_amp) * math.sin(2.1 * t + seed); yaw = math.radians(roll_amp / 2) * math.sin(1.3 * t) + math.radians(yaw_rate) * 0; hv = .04 * roll_amp * math.sin(1.7 * t + 1)
        z = ping(lake, bx, 0., .5 + hv, roll, yaw, chop, g); z = z + z[:, 600:].abs().pow(2).mean().sqrt() * .03 * torch.randn(M, NR, dtype=Cx, generator=g)
        k = roll + math.radians(bias + .3 * roll_err * torch.randn(1, generator=g, dtype=D).item())  # what the motion sensor says
        for m, h in METHODS.items():
            th, ok = angles(z, h); r = TI / FS * c / 2; th = th - k; mid = STAVE.mean().item() if h[0] == 'beam' else STAVE[h[1][-1]].item() / 2
            y, dz = r * torch.cos(th), r * torch.sin(th) + .5 + hv + mid / 2; ok = ok & (th > 0) & (dz > 1) & (dz < 3 * depth); pts[m].append(torch.stack([bx + y[ok] * math.sin(yaw), y[ok] * math.cos(yaw), dz[ok]], 1))
    T = lake.bottom(gx, gy); line = lake.bottom(gx, torch.zeros_like(gy)); out = {}
    for m, p in pts.items():
        p = torch.cat(p); E = torch.full_like(T, float('nan')); ix, iy = (p[:, 0] / DPOS).floor().long(), ((p[:, 1] - 1) / DPOS).floor().long(); ok = (ix >= 0) & (ix < E.shape[0]) & (iy >= 0) & (iy < E.shape[1]); key = ix[ok] * E.shape[1] + iy[ok]; v = p[ok, 2]; o = torch.argsort(key); key, v = key[o], v[o]; u, cnt = torch.unique_consecutive(key, return_counts=True); s = 0
        for a, b in zip(u.tolist(), cnt.tolist()):
            if b >= 3: E.view(-1)[a] = v[s:s + b].median()
            s += b
        out[m] = E
    return out, T, line
def table(R):
    r = {}; T = torch.stack([x[1] for x in R]); Ln = torch.stack([x[2] for x in R]); st = (Ln - T).abs() > .4; med = lambda v, q=.5: round(torch.quantile(v[torch.randperm(len(v))[:200000]], q).item() * 100) if len(v) else None
    for m in list(METHODS) + ['depth line under the boat only']:
        E = Ln if m.startswith('depth') else torch.stack([x[0][m] for x in R]); ok = ~torch.isnan(E); e = (E - T).abs(); near, far = gy[None] < 12, gy[None] >= 12
        r[m] = dict(covered_pct=round(ok.float().mean().item() * 100), err_cm=med(e[ok]), err_near_cm=med(e[ok & near]), err_far_cm=med(e[ok & far]), err_on_structure_cm=med(e[ok & st]), worst10_cm=med(e[ok], .9))
    return r
MISS = {'shallow 4 m, flat calm, no bounce': (4., 'hump', None, 1., 0., 0.), 'shallow 4 m, surface bounce, light chop': (4., 'hump', .03, 1., 2., .3), 'shallow 4 m, choppy, rough boat': (4., 'hump', .08, 1.5, 4., .5), 'ledge 10 m, light chop': (10., 'ledge', .03, 1., 2., .3), 'ledge 10 m, 8 mph, rough': (10., 'ledge', .08, 3.5, 4., .5)}
if __name__ == '__main__':
    O = {}; t0 = time.time()
    for k, a in list(MISS.items())[:2 if Q else 5]:
        O[k] = table([one_pass(s, *a) for s in range(900 if Q else 0, 901 if Q else 8)]); print('==', k, round(time.time() - t0), 's', flush=True); [print('  ', m, v, flush=True) for m, v in O[k].items()]; json.dump(O, open('results_lake3d.json', 'w'), indent=1)
    print('DONE')
