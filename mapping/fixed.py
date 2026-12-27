"""Same physics engine and scenes, with pings long enough to reach the targets, many scenes, and baselines."""
import json, math, sys, time
import torch, torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from scenes import build_lake_batch
from afe import RealismAFE
from models import SonarHeatmapNet, focal_dice_loss, make_target_heatmap
from exp_cavity import CavityMask, EchoDecoder
from exp_multipath import build_shallow_waveguide_batch
from exp_sas import matched_filter_analytic, tdbp_image, sharpness_loss

dev = get_device()
if dev.type == 'mps':  # Mac-only gap: pool on the CPU
    _pool = F.adaptive_avg_pool1d
    F.adaptive_avg_pool1d = lambda x, k: _pool(x.cpu(), k).to(x.device)
BAND = (45e3, 75e3, 55e-6)  # the band a 2 mm grid carries cleanly
Q = '--quick' in sys.argv
OUT = {}
db = lambda a, b: 10 * torch.log10((a + 1e-30) / (b + 1e-30))
med = lambda t: round(t.float().median().item(), 2)
def say(*a): print(*a, flush=True)

def no_fish(c, rho, fm):
    return torch.where(fm, c[:, :1, :1], c), torch.where(fm, torch.full_like(rho, 1000.), rho)

# ---------- A. nulling ----------
def nulling():
    B = 2 if Q else 8
    sim = AcousticFDTD2D(dx=2e-3, c_max=2800., device=dev); n = 2300
    co = torch.tensor([[32., 119.], [32., 125.], [32., 131.], [32., 137.]], device=dev)
    c, rho, fxy, clut, fm, _ = build_lake_batch(B, fish_contrast_scale=.05, device=dev, seed=42)
    cw = c[:, 0, 0]; L = 300
    pulse = ricker_or_chirp(n, sim.dt, *BAND, dev)
    plain = pulse[None, None].repeat(B, 4, 1)
    # textbook delay-and-sum focus on the fish
    d = ((fxy[:, None] - co[None]) ** 2).sum(-1).sqrt() * sim.dx
    dl = (d.max(1, keepdim=True).values - d) / cw[:, None] / sim.dt
    i = torch.arange(n, device=dev)[None, None] - dl[..., None]
    i0 = i.floor().long(); w = i - i0
    g = lambda k: torch.where(k >= 0, pulse[k.clamp(0, n - 1)], torch.zeros((), device=dev))
    focus = g(i0) * (1 - w) + g(i0 + 1) * w
    P0 = plain[:, :, :L].pow(2).mean((1, 2), keepdim=True).sqrt()
    norm = lambda x: x / (x.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-12) * P0
    pad = lambda x: F.pad(x, (0, n - L))
    mean_in = lambda e, m: (e * m).sum((1, 2)) / m.sum((1, 2))
    x = focus[:, :, :L].clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=2e-2)
    for s in range(3 if Q else 60):
        opt.zero_grad()
        _, e = sim.forward(c, rho, pad(norm(x)), co, co, chunk_size=50, record_energy=True)
        loss = (torch.log(mean_in(e, clut) + 1e-20) - torch.log(mean_in(e, fm) + 1e-20)).sum()
        loss.backward(); opt.step()
        if s % 10 == 0: say('  null step', s, round(loss.item() / B, 3))
    waves = {'plain chirp': pad(norm(plain[:, :, :L])), 'textbook focus': pad(norm(focus[:, :, :L])), 'optimised (knows scene)': pad(norm(x)).detach()}
    def score(tx, co_, dc):
        with torch.no_grad():
            kw = dict(use_checkpoint=False)
            c_ = torch.where(clut, c, c * (1 + dc)); nf = no_fish(c_, rho, fm)
            a, e = sim.forward(c_, rho, tx, co_, co_, record_energy=True, **kw)
            b = sim.forward(*nf, tx, co_, co_, **kw)
            wa = sim.forward(c_[:, :1, :1].expand_as(c), torch.full_like(rho, 1000.), tx, co_, co_, **kw)
            t = torch.arange(n, device=dev)[None]
            t0 = (2 * d.min(1).values / cw / sim.dt)[:, None]
            win = ((t > t0 - 20) & (t < t0 + L + 120)).float()[:, None]
            fish = ((a - b).pow(2) * win).sum((1, 2)); cl = ((b - wa).pow(2) * win).sum((1, 2)); tot = (b - wa).pow(2).sum((1, 2))
            fa = (a - b).pow(2).sum((1, 2)); return db(mean_in(e, fm), mean_in(e, clut)), db(fish, cl), db(fa, tot)
    r = {}
    for cond, sh, dc in [('exact scene', 0, 0), ('boat moved 4 mm sideways', 2, 0), ('water 2C warmer', 0, .0055)]:
        co_ = co + torch.tensor([0., sh], device=dev); base = None
        for k, tx in waves.items():
            s = score(tx, co_, dc); base = base or s
            r[f'{cond} | {k}'] = dict(light_gain_db=med(s[0] - base[0]), echo_gain_db=med(s[2] - base[2]), fish_vs_all_clutter_db=med(s[2]))
            say('  ', cond, '|', k, r[f'{cond} | {k}'])
    OUT['nulling'] = r

# ---------- B. cavity ----------
def fit(make, loss_fn, X, Y, steps, lr=1e-3):
    torch.manual_seed(0); m = make().to(dev); o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, lr * 2, total_steps=steps)
    for _ in range(steps):
        j = torch.randint(0, len(X), (64,), device=dev); xb = X[j]; xb = xb + xb.std() * 1e-3 * torch.randn_like(xb)
        l = loss_fn(m(xb), Y[j]); o.zero_grad(); l.backward(); o.step(); sch.step()
    return m.eval()

def cavity():
    H = W = 256; n = 3000; y0, y1, x0, x1 = 31, 49, 104, 152; gate = 420
    sim = AcousticFDTD2D(dx=2e-3, c_max=4400., device=dev)
    txc = torch.tensor([[28., 128.]], device=dev); rxc = torch.tensor([[28., 112.], [28., 122.], [28., 134.], [28., 144.]], device=dev)
    pulse = ricker_or_chirp(n, sim.dt, *BAND, dev)
    def ping(m, B, seed, grad=False):
        c, rho, f, *_ = build_lake_batch(B, fish_contrast_scale=.08, device=dev, seed=seed)
        if m is not None:
            pd = lambda z: F.pad(z, (x0, W - x1, y0, H - y1)); k = pd(torch.ones_like(m))
            c = c * (1 - k) + pd(1500 + m * 2900); rho = rho * (1 - k) + pd(1000 + m * 7500)
        rx = sim.forward(c, rho, pulse[None, None].repeat(B, 1, 1), txc, rxc, use_checkpoint=grad)
        return rx[:, :, gate:], f / H
    torch.manual_seed(1); cav = CavityMask(18, 48).to(dev); dec = EchoDecoder(4).to(dev)
    rnd = (torch.sigmoid(8 * F.avg_pool2d(cav.logits[None], 3, 1, 1)[0] * 4) > .5).float().detach()
    o = torch.optim.AdamW([{'params': cav.parameters(), 'lr': 5e-2}, {'params': dec.parameters(), 'lr': 1e-3}])
    N = 2 if Q else 150
    for it in range(N):
        m = torch.sigmoid((1 + 10 * it / N) * cav.logits)
        rx, y = ping(m, 4 if Q else 8, 10_000 + it, True)
        l = F.smooth_l1_loss(dec(rx + 1e-5 * torch.randn_like(rx)), y); o.zero_grad(); l.backward(); o.step()
        if it % 25 == 0: say('  cavity co-design', it, round(l.item(), 4))
    learned = (cav.logits > 0).float().detach()
    BS, ntr, nte = (8, 2, 1) if Q else (32, 80, 16); r = {}
    for name, m in [('no brass', None), ('random brass', rnd), ('co-designed brass', learned)]:
        with torch.no_grad():
            D = [ping(m, BS, 50_000 + i) for i in range(ntr + nte)]
        X = torch.cat([a for a, _ in D]); Y = torch.cat([b for _, b in D]); X = X + 1e-5 * torch.randn_like(X); k = ntr * BS
        guess = ((Y[:k].mean(0) - Y[k:]) * 512).norm(dim=-1)
        r['guess the average spot'] = dict(median_err_mm=med(guess))
        for ch, sel in [(4, [0, 1, 2, 3]), (1, [1])]:
            mod = fit(lambda: EchoDecoder(ch), F.smooth_l1_loss, X[:k][:, sel], Y[:k], 20 if Q else 3000)
            with torch.no_grad(): e = (mod(X[k:][:, sel]) - Y[k:]) * 512
            r[f'{name}, {ch} ch'] = dict(median_err_mm=med(e.norm(dim=-1)), depth_mm=med(e[:, 0].abs()), side_mm=med(e[:, 1].abs()))
            say('  ', name, ch, 'ch', r[f'{name}, {ch} ch'], 'guess', med(guess))
    OUT['cavity'] = r

# ---------- C. SAS ----------
def sas():
    P = 16; sim = AcousticFDTD2D(dx=2e-3, c_max=2800., device=dev); n = 2600
    pulse = ricker_or_chirp(n, sim.dt, *BAND, dev); trust = [.02, .3, 3., 30.]; rows = {w: [] for w in trust}; base = []
    gy, gx = torch.meshgrid(torch.linspace(80., 195., 96, device=dev), torch.linspace(48., 208., 128, device=dev), indexing='ij')
    corr = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
    for seed in range(2 if Q else 24):
        c, rho, *_ = build_lake_batch(1, temp_range=(15., 15.), fish_contrast_scale=.1, device=dev, seed=seed)
        ce = c[0, 30, 30].item(); torch.manual_seed(seed + 100); R = lambda: torch.randn(P, device=dev)
        yt = 40 + 5.6 * torch.sin(torch.linspace(0, 3.2 * math.pi, P, device=dev)) + 1.2 * R(); xt = torch.linspace(56., 200., P, device=dev) + 2.4 * R()
        yi, xi = yt + 2.4 * R(), xt + 1.6 * R(); co = torch.stack([yt, xt], -1)[:, None]
        with torch.no_grad():
            rx = sim.forward(c.expand(P, -1, -1), rho.expand(P, -1, -1), pulse[None, None].repeat(P, 1, 1), co, co, use_checkpoint=False)[:, 0]
            z = matched_filter_analytic(rx, pulse); z[:, :300] = 0
            im = lambda y, x: tdbp_image(z, y, x, gy, gx, sim.dx, sim.dt, ce)
            best, naive = im(yt, xt), im(yi, xi)
        dm = lambda u: (u - u.mean()).pow(2); e = lambda y, x: (dm(y - yt) + dm(x - xt)).mean().sqrt().item() * 2
        base.append([e(yi, xi), corr(naive, best), -sharpness_loss(naive).item(), -sharpness_loss(best).item()])
        for w in trust:
            a = torch.zeros(P, device=dev, requires_grad=True); b = torch.zeros(P, device=dev, requires_grad=True); o = torch.optim.Adam([a, b], lr=.12)
            for s in range(1, 121):
                yh, xh = yi + a - a.mean(), xi + b - b.mean()
                l = sharpness_loss(tdbp_image(z, yh, xh, gy, gx, sim.dx, sim.dt, ce, coherent=s > 40)) + w * (a.pow(2).mean() + b.pow(2).mean())
                o.zero_grad(); l.backward(); o.step()
            with torch.no_grad():
                yh, xh = yi + a - a.mean(), xi + b - b.mean(); auto = im(yh, xh)
                rows[w].append([e(yh, xh), corr(auto, best), -sharpness_loss(auto).item()])
            if seed == 0 and w == .02: torch.save([naive.cpu(), auto.cpu(), best.cpu()], 'sas_fixed.pt')
    B = torch.tensor(base); m = B.median(0).values.tolist(); r = {'motion sensor only': dict(pose_err_mm=round(m[0], 2), match_to_perfect=round(m[1], 3), sharpness=round(m[2], 1)), 'perfect position': dict(sharpness=round(m[3], 1))}
    for w in trust:
        A = torch.tensor(rows[w]); m = A.median(0).values.tolist()
        r[f'autofocus, sensor trust {w}'] = dict(pose_err_mm=round(m[0], 2), match_to_perfect=round(m[1], 3), sharpness=round(m[2], 1), scenes_better=f'{int((A[:, 1] > B[:, 1]).sum())}/{len(A)}')
    OUT['sas'] = r
    for k, v in r.items(): say('  ', k, v)

# ---------- F. plain sonar finding a fish ----------
def das():
    from realism import HardRealismAFE, build_hard_lake_batch
    from scoreboard import classical_das_heatmap
    N = 16 if Q else 256; n = 2300; sim = AcousticFDTD2D(dx=2e-3, c_max=2800., device=dev); roi = (65, 165, 50, 206); r = {}
    pulse = ricker_or_chirp(n, sim.dt, *BAND, dev); tc = torch.tensor([[32., 128.]], device=dev); rc = torch.tensor([[32., 113.], [32., 123.], [32., 133.], [32., 143.]], device=dev)
    afe = HardRealismAFE(dt=sim.dt, f_center=60e3, adc_bits=14, blank_steps=260).to(dev)
    def maps(k, seed, con, clean):
        H, F_ = [], []
        for i in range(N // 16):
            b = build_hard_lake_batch(16, temp_range=(10., 20.), n_fish_range=(k, k), fish_contrast_scale=con, thermocline=not clean, bubbles=not clean, device=dev, seed=seed + i)
            with torch.no_grad():
                d, _ = afe(sim.forward(b['c'], b['rho'], pulse[None, None].repeat(16, 1, 1), tc, rc, use_checkpoint=False))
                H.append(classical_das_heatmap(d, pulse, tc[0], rc, roi, sim.dx, sim.dt, 1480.)); F_.append(b['fish_xy'][:, 0])
        return torch.cat(H)[:, 0], torch.cat(F_)
    yy = torch.linspace(65, 165, 64, device=dev)[:, None]; xx = torch.linspace(50, 206, 64, device=dev)[None]
    for con in (.05, .3):
        e, _ = maps(0, 1000, con, False); f, xy = maps(1, 5000, con, False)
        near = lambda h, p: (h * (((yy[None] - p[:, 0, None, None]) ** 2 + (xx[None] - p[:, 1, None, None]) ** 2) < 64)).amax((1, 2))
        th = torch.quantile(e.amax((1, 2)), .95); tl = torch.quantile(near(e, xy), .95)
        i = f.flatten(1).argmax(1); py, px = yy[:, 0][i // 64], xx[0][i % 64]; hit = lambda p: round((((py - p[:, 0]) ** 2 + (px - p[:, 1]) ** 2).sqrt() < 12).float().mean().item() * 100, 1)
        r[f'fish contrast {con}'] = dict(gemini_score_loudest_anywhere_pct=round((f.amax((1, 2)) >= th).float().mean().item() * 100, 1), loud_at_the_fish_pct=round((near(f, xy) >= tl).float().mean().item() * 100, 1), brightest_spot_is_fish_pct=hit(xy), chance_pct=hit(xy.roll(1, 0)))
        say('  ', con, r[f'fish contrast {con}'])
    OUT['das'] = r

# ---------- D. multipath ----------
def multipath():
    H, W, roi, n = 128, 192, (28, 92, 64, 156), 1700; r = {}
    BS, ntr, nte = (8, 2, 1) if Q else (32, 100, 16)
    for mirror in (False, True):
        sim = AcousticFDTD2D(h=H, w=W, dx=2e-3, c_max=2600., n_pml=20, free_surface_top=mirror, device=dev)
        pulse = ricker_or_chirp(n, sim.dt, *BAND, dev); afe = RealismAFE(dt=sim.dt, f_center=60e3).to(dev)
        tc = torch.tensor([[56., 32.]], device=dev); X, Y = [], []
        with torch.no_grad():
            for i in range(ntr + nte):
                c, rho, wm, f = build_shallow_waveguide_batch(BS, H, W, use_mirror=mirror, device=dev, seed=i)
                rx = sim.forward(c, rho, pulse[None, None].repeat(BS, 1, 1), tc, tc, water_mask=wm, use_checkpoint=False)
                X.append(afe(rx[:, :, 240:])[0]); Y.append(f)
        X, Y = torch.cat(X), torch.cat(Y); k = ntr * BS; T = make_target_heatmap(Y, roi, sigma=2.2)
        m = fit(lambda: SonarHeatmapNet(1), focal_dice_loss, X[:k], T[:k], 20 if Q else 3000)
        with torch.no_grad(): pk = torch.cat([m(q).flatten(1).argmax(-1) for q in X[k:].split(64)])
        py = (pk // 64) / 63. * 64 + 28; px = (pk % 64) / 63. * 92 + 64; f = Y[k:]
        def err(f):
            j = ((py[:, None] - f[..., 0]) ** 2 + (px[:, None] - f[..., 1]) ** 2).min(1).indices; g = f[torch.arange(len(f), device=dev), j]
            return dict(depth_mm=med((py - g[:, 0]).abs() * 2), range_mm=med((px - g[:, 1]).abs() * 2))
        nm = 'surface mirror' if mirror else 'no mirror'
        r[nm] = err(f); r[nm + ', answers shuffled (chance)'] = err(f.roll(1, 0)); say('  ', nm, r[nm], 'chance', r[nm + ', answers shuffled (chance)'])
    OUT['multipath'] = r

# ---------- E. ADC ----------
def adc():
    B = 2 if Q else 16; sim = AcousticFDTD2D(dx=2e-3, c_max=2800., device=dev); n = 2300; r = {}
    co = torch.tensor([[32., 119.], [32., 125.], [32., 131.], [32., 137.]], device=dev)
    tx = ricker_or_chirp(n, sim.dt, *BAND, dev)[None, None].repeat(B, 4, 1)
    c, rho, _, _, fm, _ = build_lake_batch(B, fish_contrast_scale=.04, device=dev, seed=99)
    with torch.no_grad():
        a = sim.forward(c, rho, tx, co, co, use_checkpoint=False)[:, :, 300:]; b = sim.forward(*no_fish(c, rho, fm), tx, co, co, use_checkpoint=False)[:, :, 300:]
        r['clutter_over_fish_db'] = med(db(b.pow(2).mean((1, 2)), (a - b).pow(2).mean((1, 2))))
        for bits in (8, 10, 12, 14, 32):
            f = RealismAFE(dt=sim.dt, f_center=60e3, adc_bits=bits, v_ref=.05).to(dev)
            torch.manual_seed(0); x, cl = f(a); torch.manual_seed(0); y, _ = f(b); torch.manual_seed(1); y2, _ = f(b)
            r[f'{bits} bit'] = dict(clipped_pct=round(cl * 100, 2), fish_snr_db=med(db((x - y).pow(2).mean((1, 2)), (y - y2).pow(2).mean((1, 2)) / 2)))
    OUT['adc'] = r; say('  ', r)

ONLY = [a for a in sys.argv[1:] if a[0] != '-']
for fn in [f for f in (adc, das, sas, nulling, multipath, cavity) if not ONLY or f.__name__ in ONLY]:
    t = time.time(); say('==', fn.__name__)
    try: fn()
    except Exception as e:
        import traceback; traceback.print_exc(); OUT[fn.__name__] = repr(e)
    say('   sec', round(time.time() - t)); json.dump(OUT, open('results_' + ('_'.join(ONLY) or 'all') + '.json', 'w'), indent=1)
say('ALLDONE')
