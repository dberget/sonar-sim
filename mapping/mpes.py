"""Side-looking depth mapping, full-wave 2D: 2 receivers vs 3 vs 6, on the same echoes, with and without a wavy surface overhead."""
import json, math, sys, torch, torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from exp_sas import matched_filter_analytic
from scenes import freshwater_sound_speed
from swath import bottom, H, W, DX, yy, xx
dev = get_device(); Q = '--quick' in sys.argv; sy, sx, n, M, F0 = 60., 40., 9600, 6, 60e3; PINGS = 4 if Q else 8; NS = 1 if Q else 10; SEED0 = 700 if Q else 0
ROW = torch.arange(M).float() * 6  # half a wavelength apart
B = torch.arange(60, 821, 16.)
def sim_(mirror): return AcousticFDTD2D(h=H, w=W, dx=DX, c_max=2800., free_surface_top=mirror, device=dev)
def calibrate():  # the 2 mm grid carries sound slightly slow; measure that once in plain water
    s = sim_(False); p = ricker_or_chirp(n, s.dt, 45e3, 75e3, 55e-6, dev); c = freshwater_sound_speed(torch.tensor(18.)).item(); N = 4200
    with torch.no_grad(): r = s.forward(torch.full((1, H, W), c, device=dev), torch.full((1, H, W), 1000., device=dev), p[None, None, :N], torch.tensor([[150., 100.]], device=dev), torch.tensor([[150., 300.], [150., 700.]], device=dev), use_checkpoint=False)[0]
    k = matched_filter_analytic(r, p[:N]).abs().argmax(-1).float(); return (400 * DX / ((k[1] - k[0]) * s.dt)).item() / c
def ping(seed, surf, thermo, roll_deg):
    s = sim_(surf > 0); p = ricker_or_chirp(n, s.dt, 45e3, 75e3, 55e-6, dev); top, g = bottom(seed); C, R, Wm = [], [], []
    for i in range(PINGS):
        r = F.avg_pool1d(F.pad(torch.randn(1, 1, W, generator=g), (2, 2), mode='reflect'), 5, 1)[0, 0] * 2 * 5 ** .5; u = torch.rand(2, generator=g)
        rock = yy >= (top + r).to(dev)[None]; t = 18. - (8 * torch.sigmoid((yy - 150) / 8) if thermo else 0 * yy)
        C.append(torch.where(rock, 2000., freshwater_sound_speed(t))); R.append(torch.where(rock, 1900., 1000.)); Wm.append((yy > 24 + (surf - 1) * 3 * torch.sin(xx * (.03 + .04 * u[0].item()) + 6.28 * u[1].item())).float())
    a = roll_deg * torch.randn(PINGS, generator=g) * math.pi / 180
    rx = torch.stack([torch.stack([sy + ROW * math.cos(b), sx - ROW * math.sin(b)], -1) for b in a.tolist()]).to(dev)
    with torch.no_grad(): e = s.forward(torch.stack(C), torch.stack(R), p[None, None].repeat(PINGS, 1, 1), torch.tensor([[sy, sx]], device=dev), rx, water_mask=torch.stack(Wm) if surf else None, use_checkpoint=False)
    e[..., :800] = 0; e = e + e[..., 2500:].pow(2).mean().sqrt() * 10 ** (-35 / 20) * torch.randn_like(e)
    return torch.stack([matched_filter_analytic(q, p) for q in e]).cpu(), top, s.dt
def land(sn, row_c, t_idx, dt, c, good, est_w=None):  # angle + travel time -> bottom points -> one depth per 16-cell bin
    L = t_idx * dt * c / DX; rho = (L ** 2 - row_c ** 2) / (2 * (L + row_c * sn)).clamp(min=1.); cs = (1 - sn ** 2).clamp(min=0).sqrt()
    X, Y = (sx + rho * cs), (sy + row_c + rho * sn); ok = good & (Y > sy + 50) & (Y < H - 4); X, Y = X[ok], Y[ok]
    out = torch.full((len(B),), float('nan'))
    for i, b in enumerate(B):
        q = Y[(X - b).abs() < 10]
        if len(q) >= 8: out[i] = q.median()
    return out
TI = torch.arange(1000, n - 60, 20); win = torch.hann_window(121)[None, None]
def smooth(v): return torch.complex(F.conv1d(v.real.reshape(-1, 1, n), win, padding=60), F.conv1d(v.imag.reshape(-1, 1, n), win, padding=60)).reshape(v.shape)[..., TI]
def phase(z, dt, c, rows):  # 2 or 3 receivers, angle from phase
    k0 = 2 * math.pi * F0 * DX / c; pr = lambda a, b: smooth(z[:, a] * z[:, b].conj()); pw = lambda a: smooth(z[:, a].abs() ** 2 + 0j).real
    sn = -torch.angle(pr(0, rows[1])) / (k0 * ROW[rows[1]]); far = rows[-1]
    if len(rows) == 3: w = k0 * ROW[far]; ph = torch.angle(pr(0, far)); sn = (-ph + 2 * math.pi * torch.round((sn * w + ph) / (2 * math.pi))) / w
    coh = pr(0, far).abs() / (pw(0) * pw(far)).sqrt().clamp(min=1e-30); return land(sn.clamp(-1, 1), ROW[far].item() / 2, TI[None].float(), dt, c, (coh > .8) & (sn.abs() < .995))
ANG = torch.deg2rad(torch.arange(-60., 90., 1.5))
def beams(z, dt, c, adaptive):  # 6 receivers, look in every direction with true time delays, keep the strongest direction below the horizon
    f = torch.fft.fftfreq(n, dt); Z = torch.fft.fft(z, dim=-1); P_ = []
    for th in ANG:
        y = torch.fft.ifft(Z * torch.exp(-2j * math.pi * f * (ROW * DX * math.sin(th) / c)[:, None])[None], dim=-1)
        if adaptive:
            R = smooth(torch.einsum('pit,pjt->pijt', y, y.conj())).permute(0, 3, 1, 2); tr = R.diagonal(dim1=-2, dim2=-1).real.mean(-1)
            R = R + (.03 * tr + 1e-20)[..., None, None] * torch.eye(M); o = torch.ones(*R.shape[:-1], 1, dtype=R.dtype); P_.append(1 / (o.mH @ torch.linalg.solve(R, o)).real[..., 0, 0].clamp(min=1e-30))
        else: P_.append(smooth(y.sum(1).abs() ** 2 + 0j).real)
    P_ = torch.stack(P_, -1); down = ANG > math.radians(3); Pd = P_.masked_fill(~down, 0); k = Pd.argmax(-1).clamp(1, len(ANG) - 2)
    a, b, d = (torch.log(P_.gather(-1, (k + j)[..., None])[..., 0]) for j in (-1, 0, 1)); off = (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1)
    sn = torch.sin(ANG[k] + off * math.radians(1.5)); return land(sn, ROW.mean().item(), TI[None].float(), dt, c, Pd.amax(-1) > 2.5 * P_.median(-1).values)
def score(E, T):
    ok = ~torch.isnan(E); e = (E - T).abs(); flat = (T[:, :1] - T).abs(); st = flat > 25; q = lambda v, p=.5: round(v.quantile(p).item() / 2, 1) if len(v) else None  # percent of a ~200-cell depth
    return dict(covered_pct=round(ok.float().mean().item() * 100), err_pct=q(e[ok]), worst10_pct=q(e[ok], .9), bias_pct=round((E - T)[ok].median().item() / 2, 1) if ok.any() else None, err_on_structure_pct=q(e[ok & st]), flat_guess_pct=q(flat.flatten()), flat_guess_on_structure_pct=q(flat[st]), mean_err_pct=round(e[ok].mean().item() / 2, 1) if ok.any() else None, flat_mean_err_pct=round(flat.mean().item() / 2, 1))
if __name__ == '__main__':
    k = calibrate(); c = freshwater_sound_speed(torch.tensor(18.)).item() * k; print('grid sound speed correction %.4f' % k, flush=True); OUT = {}
    for name, a in (('no surface', (0, 0, 0.)), ('flat calm surface', (1, 0, 0.)), ('wavy surface', (2, 0, 0.)), ('wavy + temperature layer + half-degree roll', (2, 1, .5)))[1 if Q else 0:3 if Q else 4]:
        E = {}; T = []
        for s in range(SEED0, SEED0 + NS):
            z, top, dt = ping(s, *a); T.append(torch.stack([top[int(b) - 8:int(b) + 8].mean() for b in B]))
            for m, v in (('2 receivers, phase', phase(z, dt, c, [0, 1])), ('3 receivers, phase', phase(z, dt, c, [0, 1, 4])), ('6 receivers, plain beams', beams(z, dt, c, False)), ('6 receivers, adaptive beams', beams(z, dt, c, True))): E.setdefault(m, []).append(v)
        T = torch.stack(T); print('==', name, flush=True); OUT[name] = {}
        for m, v in E.items(): OUT[name][m] = score(torch.stack(v), T); print('  ', m, OUT[name][m], flush=True)
        torch.save((B, {m: torch.stack(v) for m, v in E.items()}, T), f'mpes_{name.split()[0]}.pt'); json.dump(OUT, open('results_mpes.json', 'w'), indent=1)
    print('DONE')
