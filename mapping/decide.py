"""Does stitching 16 pings from a bobbing 4-receiver bar beat the same bar used the ordinary way?
1 TX in the middle, 4 RX 18 mm apart, 9 mm per ping: receivers 1..3 of a ping sit (as phase centres) where 0..2 sit on the next."""
import json, math, sys, time, torch, torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from exp_sas import matched_filter_analytic
from realism import HardRealismAFE, build_hard_lake_batch
dev = get_device(); Q = '--quick' in sys.argv; NS = 4 if Q else 40; P = 16; M = 4; n = 2600; DX = 2e-3
sim = AcousticFDTD2D(dx=DX, c_max=2800., device=dev); pulse = ricker_or_chirp(n, sim.dt, 45e3, 75e3, 55e-6, dev)
afe = HardRealismAFE(dt=sim.dt, f_center=60e3, adc_bits=14, blank_steps=270, gain_jitter_db=0., delay_jitter_samples=0.).to(dev)
gy, gx = torch.meshgrid(torch.linspace(85., 190., 106, device=dev), torch.linspace(56., 200., 145, device=dev), indexing='ij')  # 1 cell per pixel
OFF = (torch.arange(M, device=dev) - 1.5) * 9
yy, xx = torch.meshgrid(torch.arange(256., device=dev), torch.arange(256., device=dev), indexing='ij')

def scene(seed, fish, thermo, con=.3):
    b = build_hard_lake_batch(1, temp_range=(15., 15.), n_fish_range=(0, 0), thermocline=thermo, bubbles=thermo, device=dev, seed=seed)
    c, rho = b['c'][0].clone(), b['rho'][0].clone(); g = torch.Generator().manual_seed(seed)
    rock = b['clutter_mask'][0] & ~b['boulder_mask'][0]; top = torch.where(rock.any(0), rock.float().argmax(0), torch.tensor(255, device=dev)).float()
    r = F.avg_pool1d(F.pad(torch.randn(1, 1, 256, generator=g), (2, 2), mode='reflect'), 5, 1)[0, 0].to(dev) * 2 * 5 ** .5  # rough bottom, ~4 mm rms
    rough = yy >= (top + r)[None]; water = torch.where(rock, c[60, 0], c)
    c = torch.where(rough, 2600., torch.where(rock, water, c)); rho = torch.where(rough, 2400., torch.where(rock, 1000., rho))
    bm = b['boulder_mask'][0]; c[bm] = 2200.; rho[bm] = 1900.
    fx = 80 + 96 * torch.rand(1, generator=g).item(); fy = 100 + max(5., top[int(fx)].item() - 25 - 100) * torch.rand(1, generator=g).item()
    if fish:
        m = ((yy - fy) ** 2 + (xx - fx) ** 2) <= 2.2 ** 2; c[m] *= 1 - con; rho[m] *= 1 - con
    return c, rho, (fy, fx), top.median().item(), b['c'][0, 30, 128].item()

def delays(y, x, ce):  # (P, M, Gh, Gw) sample index
    d = lambda X: torch.sqrt((gy - y.view(-1, *[1] * (X.ndim - 1))) ** 2 + (gx - X) ** 2 + 1e-6)
    tx = d(x.view(-1, 1, 1))[:, None]; rx = torch.sqrt((gy - y[:, None, None, None]) ** 2 + (gx - (x[:, None] + OFF)[..., None, None]) ** 2 + 1e-6)
    return (tx + rx) * DX / ce / sim.dt
def pick(z, i):  # z (P,M,T) complex, i (P,M,...) -> linear interpolation
    s = i.shape; i = i.reshape(P, M, -1).clamp(0, n - 2); k = i.floor().long(); w = i - k
    return (z.gather(2, k) * (1 - w) + z.gather(2, k + 1) * w).view(s)
def mvdr(z, i):
    K = torch.arange(-40, 41, 10, device=dev); out = 0
    for p in range(P):
        q = (i[p].reshape(M, -1)[..., None] + K).reshape(M, -1).clamp(0, n - 2); k = q.floor().long(); w = q - k
        S = (z[p].gather(1, k) * (1 - w) + z[p].gather(1, k + 1) * w).view(M, *gy.shape, len(K)).permute(1, 2, 0, 3)
        R = S @ S.mH / len(K); tr = R.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        R = (R + (0.05 * tr + 1e-20)[..., None, None] * torch.eye(M, device=dev)).cpu(); o = torch.ones(*R.shape[:2], M, 1, dtype=R.dtype)
        out = out + (1 / (o.mH @ torch.linalg.solve(R, o)).real.clamp(min=1e-30))[..., 0, 0].to(dev)
    return (out / P).sqrt()

def dpca(z, yi, top):  # heave step from overlapping phase centres, then blended with the motion sensor
    t0 = int(2 * (top - 40 - 25) * DX / 1480 / sim.dt); w = torch.zeros(n, device=dev); w[t0:min(n, t0 + 900)] = 1
    a, b = z[:-1, 1:] * w, z[1:, :-1] * w; N = 8192
    X = (torch.fft.fft(a, N) * torch.fft.fft(b, N).conj()).sum(1); X = torch.fft.ifft(X, N)  # common over 3 pairs
    L = 250; lag = torch.arange(-L, L + 1, device=dev); C = X[:, lag % N]
    prior = 2 * (yi[1:] - yi[:-1]) * DX / 1480 / sim.dt  # sensor says where to look (picks the right cycle)
    C2 = C.abs(); k = C2.argmax(1); l0 = lag[k].float()
    ph = torch.angle(C.gather(1, k[:, None]))[:, 0]; l = l0 - ph / (2 * math.pi * 60e3 * sim.dt) * 1.0
    return l, C2.max(1).values / ((a.abs() ** 2).sum((1, 2)) * (b.abs() ** 2).sum((1, 2))).sqrt()

R = {}; T = {}
for cond, thermo, rough_boat in (('plain water', 0, 0), ('thermocline+bubbles', 1, 0), ('thermocline+bubbles, rough boat', 1, 1)):
    thermo = bool(thermo)
    maps = {}; steps = []; fishpos = []
    for s in range(NS):
        g = torch.Generator().manual_seed(9000 + s); rn = lambda k=P: torch.randn(k, generator=g).to(dev)
        yt = 42 + 4 * torch.sin(torch.linspace(0, 3.2 * math.pi, P, device=dev) + 6.28 * torch.rand(1, generator=g).item()) + 1.2 * rn(); xt = 128 + (torch.arange(P, device=dev) - 7.5) * 4.5 + .4 * rn()
        yaw = torch.zeros(P, device=dev)
        if rough_boat: yt = 44 + (4 * rn()).clamp(-8, 8); xt = xt + 1.5 * rn(); yaw = (2 * rn() * math.pi / 180)  # heave jumps ~11 mm a ping, 3 mm surge jitter, 2 degree twist
        yi, xi = yt + 2.4 * rn(), xt + .8 * rn()
        for fish in (0, 1):
            c, rho, fp, top, ce = scene(s, fish, thermo)
            tx = torch.stack([yt, xt], -1)[:, None]; rx = torch.stack([yt[:, None] + OFF * torch.sin(yaw)[:, None], xt[:, None] + OFF], -1)
            with torch.no_grad():
                raw = sim.forward(c.expand(P, -1, -1), rho.expand(P, -1, -1), pulse[None, None].repeat(P, 1, 1), tx, rx, use_checkpoint=False)
                torch.manual_seed(s); d, _ = afe(raw); z = torch.stack([matched_filter_analytic(d[p], pulse) for p in range(P)]); z[..., :330] = 0
                l, q = dpca(z, yi, top)
                best = None  # sign convention settled by the data-free rule: deeper transducer -> earlier bottom echo
                dy = l * sim.dt * 1480 / 2 / DX  # a = shift(b, l): previous ping's echo is l samples later -> array moved down by dy
                A = torch.zeros(P - 1, P, device='cpu'); A[range(P - 1), range(1, P)] = 1; A[range(P - 1), range(P - 1)] = -1
                wd, wi = 1 / .15, 1 / 2.4; LHS = torch.cat([A * wd, torch.eye(P) * wi]); RHS = torch.cat([dy.cpu() * wd, yi.cpu() * wi]); yd = torch.linalg.lstsq(LHS, RHS[:, None]).solution[:, 0].to(dev)
                st = lambda y: ((y[1:] - y[:-1]) - (yt[1:] - yt[:-1])).pow(2).mean().sqrt().item() * 2
                if not fish: steps.append([st(yi), st(yd), (dy - (yt[1:] - yt[:-1])).abs().median().item() * 2])
                I = {'sensor': delays(yi, xi, ce), 'dpca': delays(yd, xi, ce), 'true': delays(yt, xt, ce)}
                V = {k: pick(z, v) for k, v in I.items()}
                O = {'one ping, 4 ch': V['sensor'][8].sum(0).abs(), '16 pings averaged, 4 ch': V['sensor'].sum(1).abs().pow(2).mean(0).sqrt(), '16 pings averaged, MVDR': mvdr(z, I['sensor']),
                     'stitched, sensor only': V['sensor'].sum((0, 1)).abs(), 'stitched, echo-tracked': V['dpca'].sum((0, 1)).abs(), 'stitched, perfect position': V['true'].sum((0, 1)).abs()}
            for k, v in O.items(): maps.setdefault(k, {0: [], 1: []})[fish].append(v.cpu())
            if s == 0 and fish and cond == 'plain water': torch.save({k: v.cpu() for k, v in O.items()} | {'fish': fp}, 'decide_maps.pt')
        fishpos.append(fp)
        if s % 10 == 0: print('  scene', s, 'step err mm: sensor %.1f, echo-tracked %.1f, raw echo lag median %.1f' % tuple(steps[-1]), flush=True)
    S = torch.tensor(steps); r = {'ping_to_ping_error_mm': dict(sensor=round(S[:, 0].median().item(), 2), echo_tracked=round(S[:, 1].median().item(), 2), scenes_under_2p5mm=f'{int((S[:, 1] < 2.5).sum())}/{NS}')}
    GY, GX = gy.cpu(), gx.cpu()
    for k, m in maps.items():
        E, Fm = torch.stack(m[0]), torch.stack(m[1]); loc = []; width = []; con = []; bg = []; hit = []
        up = GY < 150  # search water above the bottom only
        for s, (fy, fx) in enumerate(fishpos):
            near = ((GY - fy) ** 2 + (GX - fx) ** 2) < 36; ring = (((GY - 42) ** 2 + (GX - 128) ** 2).sqrt() - math.hypot(fy - 42, fx - 128)).abs() < 5
            loc.append(Fm[s][near].max()); bg.append(E[s][near].max())
            con.append(20 * math.log10(Fm[s][near].max() / Fm[s][ring & ~(((GY - fy) ** 2 + (GX - fx) ** 2) < 225)].pow(2).mean().sqrt()))
            pk = (Fm[s] * near).argmax(); i, j = divmod(pk.item(), GX.shape[1]); row = Fm[s][i]; h = row[j] * .7071; a = j
            while a > 0 and row[a] > h: a -= 1
            b = j
            while b < len(row) - 1 and row[b] > h: b += 1
            width.append((b - a) * 2.)
        loc, bg = torch.stack(loc), torch.stack(bg); th = torch.quantile(bg, .95); med = lambda v: round(torch.tensor(v).float().median().item(), 1)
        r[k] = dict(fish_found_pct_at_5pct_false=round((loc > th).float().mean().item() * 100), width_mm=med(width), fish_over_same_range_db=med(con))
    R[cond] = r; print('==', cond, flush=True); [print('  ', k, v, flush=True) for k, v in r.items()]
json.dump(R, open('results_decide.json', 'w'), indent=1); print('DONE')
