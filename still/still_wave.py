"""Same question in the full-wave 2D engine (mapping/engine.py, unchanged): sound really bounces between ice, weeds, fish and bottom.
60 kHz on a 2 mm grid. Lengths scale with wavelength, so 1 mm at 455 kHz is 7.6 mm here; motions below are given at 455 kHz."""
import sys, math, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mapping"))
import numpy as np, torch
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from exp_sas import matched_filter_analytic
dev = get_device(); H, W, DX, F0, CW = 360, 720, 2e-3, 60e3, 1420.; LAM = CW / F0 / DX; SC = 455e3 / F0 * 1e-3 / DX   # cells per "455 kHz millimetre"
ICE, M, SY, SX = 40, 12, 60., 40.; ROW = np.arange(M) * LAM / 2 * .98; N = 10800
yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
def T32(v): return torch.tensor(np.asarray(v, dtype=np.float32), device=dev)
def slow(rng, n, k): x = np.cumsum(rng.normal(size=(n, k)), 0); x -= x.mean(0); return x / (x.std(0) + 1e-9)
def world(rng, pings, weed_mm, fish_mm, fish):
    bx = np.arange(W); bot = 285 + 8 * np.sin(bx / 60 + rng.uniform(0, 6)) + np.convolve(rng.normal(size=W + 8), np.ones(9) / 9, "valid") * 4
    b = T32(bot); n = 90; wx, wy = rng.uniform(300, 620, n), 0; wy = np.interp(wx, bx, bot) - rng.uniform(4, 110, n); wr, wa = rng.uniform(1.5, 3., n), rng.uniform(.3, 1., n)
    fx = rng.uniform(400, 560); fy = np.interp(fx, bx, bot) - rng.uniform(40, 90); dw = slow(rng, pings, 2 * n).reshape(pings, 2, n) * weed_mm * SC / math.sqrt(2); df = slow(rng, pings, 2) * fish_mm * SC / math.sqrt(2)
    C, R = [], []
    for p in range(pings):
        c = torch.full((H, W), CW, device=dev); r = torch.full((H, W), 1000., device=dev); s = torch.sigmoid((yy - b[None]) / 1.); c = c + s * 280; r = r + s * 700
        X, Y = T32(wx + dw[p, 0]), T32(wy + dw[p, 1])
        for i in range(0, n, 30):
            g = torch.exp(-((xx[None] - X[i:i+30, None, None]) ** 2 + (yy[None] - Y[i:i+30, None, None]) ** 2) / T32(wr[i:i+30] ** 2)[:, None, None]) * T32(wa[i:i+30])[:, None, None]
            r = r - (g.sum(0) * 450).clamp(max=700)                       # gas-bearing weed stems
        if fish: e = ((xx - fx - df[p, 0]) / 9) ** 2 + ((yy - fy - df[p, 1]) / 3.5) ** 2; m = torch.sigmoid((1 - e) * 4); r = r * (1 - m) + 150 * m; c = c * (1 - m) + 1000 * m   # soft stand-in for a swim bladder
        ice = torch.sigmoid((ICE + 3 * torch.sin(xx / 45) - yy) / 1.); c = c * (1 - ice) + 3500 * ice; r = r * (1 - ice) + 917 * ice; C.append(c); R.append(r)
    return torch.stack(C), torch.stack(R), fx, fy, b
def shoot(rng, C, R, sway):
    P = len(C); s = AcousticFDTD2D(h=H, w=W, dx=DX, c_max=3700., device=dev); w = ricker_or_chirp(N, s.dt, 45e3, 75e3, 9e-5, dev); d = slow(rng, P, 2) * sway * SC / math.sqrt(2)
    rx = T32(np.stack([np.stack([SY + ROW + a, np.full(M, SX + b)], -1) for a, b in d])); tx = T32(np.stack([[[SY + ROW.mean() + a, SX + b]] for a, b in d]))
    with torch.no_grad(): e = s.forward(C, R, w[None, None].repeat(P, 1, 1), tx, rx, use_checkpoint=False)
    z = torch.stack([matched_filter_analytic(q, w) for q in e]).cpu().numpy(); return z, s.dt
ANG = np.deg2rad(np.arange(0, 62, 1.5)); RG = np.arange(230, 640, 2.)                      # range in cells
CAL = [1.0, 0.0]
def calibrate():                                                                          # the grid carries pulses slow; measure it in plain water with two small targets
    c0, r0 = torch.full((1, H, W), CW, device=dev), torch.full((1, H, W), 1000., device=dev); z0, dt = shoot(np.random.default_rng(1), c0, r0, 0.); g = []
    for x in (300., 520.):
        m = torch.sigmoid((1 - ((xx - x) / 3) ** 2 - ((yy - 150) / 3) ** 2) * 4)[None]; z, _ = shoot(np.random.default_rng(1), c0 * (1 - m) + 1000 * m, r0 * (1 - m) + 150 * m, 0.)
        g.append((math.hypot(x - SX, 150 - SY - ROW.mean()), np.abs((z - z0)[0, M // 2]).argmax() * dt * CW / 2 / DX))
    CAL[0] = (g[1][1] - g[0][1]) / (g[1][0] - g[0][0]); CAL[1] = g[0][1] - CAL[0] * g[0][0]; return CAL
def image(z, dt):                                                                         # [ping, range, angle], near-field focused
    t = np.arange(z.shape[-1]); o = np.zeros((len(z), len(RG), len(ANG)), complex); f = F0 * dt; off = ROW - ROW.mean()
    for j, a in enumerate(ANG):
        for m in range(M):
            L = RG + np.sqrt(RG ** 2 + off[m] ** 2 - 2 * RG * off[m] * np.sin(a)); k = (L * CAL[0] + 2 * CAL[1]) * DX / (CW * dt)
            b = [np.interp(k, t, (q[m] * np.exp(-2j * np.pi * f * t))) * np.exp(2j * np.pi * f * k) for q in z]; o[:, :, j] += np.stack(b) * np.hamming(M)[m]
    return o
def steady(Y):
    k = 4 * np.pi / LAM; A = np.stack([np.cos(ANG), np.sin(ANG)], -1); ref = Y[0].copy(); out = Y.copy(); s = np.zeros(2)
    for p in range(1, len(Y)):
        for _ in range(6): c = (Y[p] * np.exp(-1j * k * (A @ s)) * ref.conj()).sum(0); w = np.abs(c); G = k * A; s = s + np.linalg.solve((w[:, None, None] * G[:, :, None] * G[:, None]).sum(0) + 1e-12 * w.sum() * np.eye(2), (w[:, None] * G * np.angle(c)[:, None]).sum(0))
        out[p] = Y[p] * np.exp(-1j * k * (A @ s)); ref = ref + (out[p] - ref) / (p + 1)
    return out
def methods(Y): s = steady(Y); a = np.abs(Y); return {"normal picture": (a ** 2).mean(0), "picture minus average picture": ((a - a.mean(0)) ** 2).mean(0), "phase subtraction": (np.abs(Y - Y.mean(0)) ** 2).mean(0), "phase subtraction, self-steadied": (np.abs(s - s.mean(0)) ** 2).mean(0)}
def judge(I, fx, fy, b):
    X = SX + RG[:, None] * np.cos(ANG); Y = SY + ROW.mean() + RG[:, None] * np.sin(ANG); bot = np.interp(X, np.arange(W), b.cpu().numpy()); ok = (Y > ICE + 25) & (Y < bot - 12) & (X < 660); near = ok & (np.hypot(X - fx, Y - fy) < 28)
    far = ok & (np.hypot(X - fx, Y - fy) > 45); fr, fa = math.hypot(fx - SX, fy - SY - ROW.mean()), math.asin((fy - SY - ROW.mean()) / math.hypot(fx - SX, fy - SY - ROW.mean()))
    ghost = far & (RG[:, None] > fr) & (np.abs(ANG - fa) < math.radians(9)); rest = far & ~ghost                     # directly behind the fish: its moving shadow
    d = lambda a, b: 10 * math.log10(I[a].max() / I[b].max()); return d(near, far), d(near, rest)
if __name__ == "__main__":
    print('grid calibration', [round(v, 3) for v in calibrate()], flush=True); P = 8; NS = int(sys.argv[1]); T = time.time(); out = {}
    for sway, weed in ((0., 0.), (.05, 0.), (.2, 0.), (1., 0.), (.2, .2)):
        acc = {}
        for k in range(NS):
            rng = np.random.default_rng(70 + k); C, R, fx, fy, b = world(rng, P, weed, 1., True); z, dt = shoot(np.random.default_rng(900 + k), C, R, sway)
            assert np.isfinite(z).all(); z = z + np.random.default_rng(5).normal(size=z.shape) * np.abs(z[..., 3000:]).std() * 10 ** (-35 / 20)
            for m, I in methods(image(z, dt)).items(): acc.setdefault(m, []).append([round(q, 1) for q in judge(I, fx, fy, b)])
        out[f"sway {sway} mm, weeds {weed} mm"] = acc; print(f"== sway {sway} mm, weeds moving {weed} mm, fish moving 1 mm  ({time.time() - T:.0f} s)", flush=True)
        for m, v in acc.items(): a = np.array(v); print(f"   {m:34s} fish vs strongest other spot: median {np.median(a[:, 0]):6.1f} dB, wins {(a[:, 0] > 0).sum()}/{len(a)} | ignoring the ghost behind it: {np.median(a[:, 1]):6.1f} dB, wins {(a[:, 1] > 0).sum()}/{len(a)}", flush=True)
        Path(__file__).with_name("results_still_wave.json").write_text(json.dumps(out, indent=1))
