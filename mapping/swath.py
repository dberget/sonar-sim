"""Side-looking depth mapping: a sensor near the surface, stacked receivers, angle of each echo from the phase between them.
2 mm cells, 25 mm wavelength. Depth ~ 16 wavelengths, swath out to ~4x depth."""
import json, math, sys, torch, torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from exp_sas import matched_filter_analytic
from scenes import freshwater_sound_speed
dev = get_device(); Q = '--quick' in sys.argv; H, W, DX = 336, 896, 2e-3; sy, sx = 50., 40.; n = 9600; PINGS = 4 if Q else 8; NS = 2 if Q else 12
ROWS = torch.tensor([0., 6., 24.])  # half a wavelength apart, then 1.5 more: coarse pair picks the cycle, wide pair gives the precision
yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing='ij')
def bottom(seed):
    g = torch.Generator().manual_seed(seed); u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item(); x = torch.arange(W).float()
    return (250 + u(-.06, .06) * (x - 40) - u(20, 70) * torch.exp(-.5 * ((x - u(250, 650)) / u(40, 90)) ** 2) + u(3, 10) * torch.sin(x * u(.01, .03) + u(0, 6))).clamp(150, 300), g
def run(seed, mirror, thermo, roll_deg, noise_db=-35):
    sim = AcousticFDTD2D(h=H, w=W, dx=DX, c_max=2800., free_surface_top=mirror, device=dev); pulse = ricker_or_chirp(n, sim.dt, 45e3, 75e3, 55e-6, dev)
    top, g = bottom(seed); C, Rh = [], []
    for p in range(PINGS):  # each ping lands on a new strip of the same bottom: same shape, new roughness
        r = F.avg_pool1d(F.pad(torch.randn(1, 1, W, generator=g), (2, 2), mode='reflect'), 5, 1)[0, 0] * 2 * 5 ** .5
        t = torch.full((H, W), 18., device=dev) - (8 * torch.sigmoid((yy - 150) / 8) if thermo else 0); cw = freshwater_sound_speed(t)
        rock = yy >= (top + r).to(dev)[None]; C.append(torch.where(rock, 2000., cw)); Rh.append(torch.where(rock, 1900., 1000.))
    roll = roll_deg * torch.randn(PINGS, generator=g) * math.pi / 180
    rxc = torch.stack([torch.stack([sy + ROWS * math.cos(a), sx - ROWS * math.sin(a)], -1) for a in roll.tolist()]).to(dev); txc = torch.tensor([[sy, sx]], device=dev)
    with torch.no_grad(): rx = sim.forward(torch.stack(C), torch.stack(Rh), pulse[None, None].repeat(PINGS, 1, 1), txc, rxc, use_checkpoint=False)
    rx[..., :700] = 0; rx = rx + rx[..., 2000:].pow(2).mean().sqrt() * 10 ** (noise_db / 20) * torch.randn_like(rx)
    z = torch.stack([matched_filter_analytic(q, pulse) for q in rx]).cpu(); ce = freshwater_sound_speed(torch.tensor(18.)).item()
    k = torch.hann_window(121)[None, None]; sm = lambda v: torch.complex(F.conv1d(v.real[:, None], k, padding=60), F.conv1d(v.imag[:, None], k, padding=60))[:, 0]
    pr = lambda a, b: sm(z[:, a] * z[:, b].conj()); pw = lambda a: F.conv1d(z[:, a].abs()[:, None] ** 2, k, padding=60)[:, 0]
    coh = pr(0, 2).abs() / (pw(0) * pw(2)).sqrt().clamp(min=1e-30)
    cyc = 60e3 / ce * DX * 2 * math.pi  # radians per cell of path difference
    pa, pb = torch.angle(pr(0, 1)), torch.angle(pr(0, 2))  # lower rows hear a bottom echo earlier
    s1 = -pa / (cyc * 6); s2r = cyc * 24; m = torch.round((s1 * s2r + pb) / (2 * math.pi)); s = (-pb + 2 * math.pi * m) / s2r
    if SIGN < 0: s = -s
    R = torch.arange(n) * sim.dt * ce / 2 / DX; X, Y, K = [], [], []
    ok = (coh > .85) & (s.abs() < .995) & (R[None] > 120)
    th = torch.asin(s.clamp(-1, 1)); L = 2 * R[None]; rho = (L ** 2 - 144) / (2 * (L + 12 * torch.sin(th))).clamp(min=1.); x = sx + rho * torch.cos(th); y = sy + 12 + rho * torch.sin(th);  # exact: sender at row 0, angle seen from 12 cells lower
    keep = ok & (y > sy + 40) & (y < H) & (x < W - 30)
    xs, ys = x[keep], y[keep]; B = torch.arange(60, 861, 16.); est = torch.full((len(B),), float('nan'))
    for i, b in enumerate(B):
        q = ys[(xs - b).abs() < 10]
        if len(q) > 60: est[i] = q.median()
    true = torch.stack([top[int(b) - 8:int(b) + 8].mean() for b in B]); return B, est, true
SIGN = 1
if __name__ == '__main__':
    B, e, t = run(999, False, False, 0.)  # settle the sign once, on a scene not scored
    a = (e - t).abs(); ok = ~torch.isnan(e); cover = ok.float().mean()
    if cover < .3:
        SIGN = -1; B, e, t = run(999, False, False, 0.)
    print('sign', SIGN, 'coverage', round((~torch.isnan(e)).float().mean().item(), 2), flush=True); OUT = {}
    for name, mi, th, ro in (('clean', False, False, 0.), ('thermocline', False, True, 0.), ('half-degree roll error', False, False, .5), ('surface bounce', True, False, 0.), ('all of them', True, True, .5)):
        E = []; Tt = []
        for s in range(NS):
            B, e, t = run(s, mi, th, ro); E.append(e); Tt.append(t)
            if s == 0: torch.save((B, e, t), f'swath_{name.split()[0]}.pt')
        E, Tt = torch.stack(E), torch.stack(Tt); d = (B - sx) / 200; r = {}
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4.1)):
            k = (d >= lo) & (d < hi); err = (E[:, k] - Tt[:, k]).abs() / (Tt[:, k] - sy) * 100; ok = ~torch.isnan(err); flat = ((Tt[:, k] - Tt[:, :1]).abs() / (Tt[:, k] - sy) * 100)
            r[f'{lo}-{int(hi)}x depth out'] = dict(covered_pct=round(ok.float().mean().item() * 100), typical_err_pct_of_depth=round(err[ok].median().item(), 1) if ok.any() else None, worst10_err_pct=round(err[ok].quantile(.9).item(), 1) if ok.any() else None, assume_flat_err_pct=round(flat.median().item(), 1))
        OUT[name] = r; print('==', name); [print('  ', a, b, flush=True) for a, b in r.items()]
        json.dump(OUT, open('results_swath.json', 'w'), indent=1)
    print('DONE')
