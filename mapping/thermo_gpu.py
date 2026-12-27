"""Does water temperature bend sound as much as the ray maths says, and does a thermometer string fix it? Full-wave GPU simulator: bending is not programmed in, it comes from the water.
Scale model of 4 m of water out to 24 m: 56.5 cells per metre, 2 mm cells."""
import math, random, time, torch, torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from exp_sas import matched_filter_analytic
dev = get_device(); U = 56.5; TOP = 170.; H, W = 452, 1500; SY, SX = TOP + .5 * U, 40.; BOT = TOP + 4 * U; PINGS = 8; F0 = 60e3
cw = lambda T: 1402.39 + 5.038 * T - .0581 * T * T + 3.34e-4 * T ** 3
warm = lambda z: 24 - 4 * min(max(z, 0) / 1.5, 1); flat = lambda z: 20.
def wave(prof):
    s = AcousticFDTD2D(h=H, w=W, dx=2e-3, c_max=2200., device=dev); n = int(2 * 25.2 * U / (1450 * s.dt / 2e-3) * 1.04) + 400; p = ricker_or_chirp(n, s.dt, 45e3, 75e3, 55e-6, dev); g = torch.Generator().manual_seed(5); yy = torch.arange(H, device=dev)[:, None].float()
    cwat = torch.tensor([cw(prof((y - TOP) / U)) for y in range(H)], device=dev).float()[:, None].expand(H, W); C, R = [], []
    for _ in range(PINGS): r = F.avg_pool1d(F.pad(torch.randn(1, 1, W, generator=g), (2, 2), mode='reflect'), 5, 1)[0, 0] * 3.5 * 5 ** .5; rock = yy >= (BOT + r).to(dev)[None]; C.append(torch.where(rock, 2000., cwat)); R.append(torch.where(rock, 1900., 1000.))
    rx = torch.tensor([[SY - 3, SX], [SY + 3, SX]], device=dev)
    with torch.no_grad(): e = s.forward(torch.stack(C), torch.stack(R), p[None, None].repeat(PINGS, 1, 1), torch.tensor([[SY, SX]], device=dev), rx, use_checkpoint=False)
    return torch.stack([matched_filter_analytic(q, p) for q in e]).cpu(), s.dt, n
def measured(z, dt, n):  # echo time and arrival angle only: what a sonar would have
    k = torch.hann_window(241)[None, None]; x = (z[:, 0] * z[:, 1].conj()).sum(0, keepdim=True); sm = torch.complex(F.conv1d(x.real[None], k, padding=120), F.conv1d(x.imag[None], k, padding=120))[0, 0]
    c0 = cw(PROF(.5)); return -torch.angle(sm) / (2 * math.pi * F0 / c0 * 6 * 2e-3)
def ray(prof, th, t):  # follow a bent ray for time t (one way, seconds in the scale model)
    p = math.cos(th) / cw(prof(.5)); z, x, left, h = .5, 0., t, .01
    while left > 1e-9:
        c = cw(prof(z)); k = p * c
        if k >= 1 or z > 9: return x, z
        s = math.sqrt(1 - k * k); d = min(h, left * s * c / (U * 2e-3)); x += d * k / s; left -= d * U * 2e-3 / (s * c); z += d
    return x, z
random.seed(3)
def string(prof, n, err):
    zs = [.1 + 3.8 * i / (n - 1) for i in range(n)]; T = [prof(z) + random.gauss(0, err) for z in zs]
    def q(z):
        if z <= zs[0]: return T[0]
        for i in range(n - 1):
            if z <= zs[i + 1]: f = (z - zs[i]) / (zs[i + 1] - zs[i]); return T[i] * (1 - f) + T[i + 1] * f
        return T[-1]
    return q
t0 = time.time(); GV = .9665; res = {}
for name, PROF in (('even water (control)', flat), ('sunny day, 4 C warmer on top', warm)):
    z, dt, n = wave(PROF); sn = measured(z, dt, n); print(name, 'simulated in', round(time.time() - t0), 's on', dev, flush=True); c0 = cw(PROF(.5)); arms = {'straight lines (no correction)': [lambda z: PROF(.5)]}
    if PROF is warm: arms['perfect temperature profile'] = [warm]; arms['6 thermometers, 0.2 C error each'] = [string(warm, 6, .2) for _ in range(12)]; arms['3 thermometers, 0.5 C error each'] = [string(warm, 3, .5) for _ in range(12)]
    for a, profs in arms.items():
        B = {}
        for q in profs:
            for i in range(int(6 * U * 2 / (1450 * dt / 2e-3)), n - 130, 60):
                th = math.asin(max(-.999, min(.999, sn[i].item())))
                if th <= 0.01: continue
                x, d = ray(q, th, i * dt / 2 * GV)  # ends within 1 ns
                for lo in (6, 10, 14, 18, 22):
                    if lo <= x < lo + 4: B.setdefault(lo, []).append((d - 4) * 100)
        res[name, a] = {lo: torch.tensor(v).median().item() for lo, v in B.items()}
base = res['even water (control)', 'straight lines (no correction)']
print('\ndepth error in cm, full-size equivalent, after removing the grid error seen in even water\n' + ' ' * 38 + ''.join(f'{lo}-{lo+4} m'.rjust(10) for lo in (6, 10, 14, 18, 22)))
for (n_, a), v in res.items(): print(('control: raw' if 'control' in n_ else a).ljust(38) + ''.join((f'{v[lo] - (0 if "control" in n_ else base.get(lo, 0)):+.0f}' if lo in v else '-').rjust(10) for lo in (6, 10, 14, 18, 22)))
print('ray maths predicts, uncorrected:'.ljust(38), end='')
def pred(xt):
    lo, hi = 1e-3, 1.5
    for _ in range(40):
        m = (lo + hi) / 2; p = math.cos(m) / cw(warm(.5)); z, x, t = .5, 0., 0.
        while z < 4 and x < 99:
            k = p * cw(warm(z))
            if k >= 1: x = 99; break
            s = math.sqrt(1 - k * k); x += .005 * k / s; t += .005 / (s * cw(warm(z))); z += .005
        if x > xt: lo = m
        else: hi = m
    return .5 + t * cw(warm(.5)) * math.sin(hi) - 4
print(''.join(f'{pred(lo + 2) * 100:+.0f}'.rjust(10) for lo in (6, 10, 14, 18, 22)))
