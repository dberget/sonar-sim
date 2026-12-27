"""A fish swims into weeds, freezes 5 s, leaves. Calibrated link model (lake3d/chirp/link unchanged), 20 pings/s for 40 s.
Pole sway 3 axes + twist, weed stems waving at 0.3-1 Hz. FREQ=200000 moves the model off its 455 kHz calibration (transducer numbers are then guesses)."""
import os, sys, json, math, time; os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "arrays")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import lake3d
FREQ = float(os.environ.get("FREQ", 455000)); lake3d.F = FREQ; lake3d.K = 2 * math.pi * FREQ / lake3d.C
import numpy as np, torch
from lake3d import C, TILT, phasor
from chirp import receive
from aperture import geometry
from link import Array, Budget
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
BW = 150000 if FREQ > 3e5 else 60000; NB, PRF, NP, CH = 5, 20., 800, 100; T = np.arange(NP) / PRF; CELLS, FC = 4, 1
ANG = np.deg2rad(np.arange(4, 50.01, .75)); f = FREQ + ((np.arange(NB) + .5) / NB - .5) * BW; K1 = 2 * np.pi * f / C
def slow(rng, shape, lo, hi):
    h = lo + (hi - lo) * rng.random((5, *shape)); p = 2 * np.pi * rng.random((5, *shape)); a = rng.normal(size=(5, *shape)); t = T.reshape(-1, *([1] * len(shape)))
    return sum(a[j] * np.sin(2 * np.pi * h[j] * t + p[j]) for j in range(5)) / np.sqrt((a ** 2).sum(0) / 2)
def turn(X, roll, yaw):                                        # small rotations of the sonar = opposite rotation of the world. X [ping, point, 3]
    x, y, h = X[..., 0], X[..., 1], X[..., 2]; r, w = roll[:, None], yaw[:, None]; return np.stack([x + w * y, y - w * x - r * h, h + r * y], -1)
def fire(X, amp, R, z, seed, skew, ns, watts):                 # X [cell, ping, point, 3], in chunks to save memory
    out = []; c = len(R); r = torch.tensor(R); b = Budget("A", watts=watts, temp=3); hw = Array(b, z, 1, seed + 31000, list(R), CH, BW)
    for k in range(0, NP, CH):
        x = torch.tensor(X[:, k:k + CH].reshape(-1, X.shape[2], 3)); a = torch.tensor(np.broadcast_to(amp[:, None], (c, CH, *amp.shape[1:])).reshape(-1, *amp.shape[1:]).copy())
        n = torch.tensor(np.random.default_rng(seed * 100 + k).normal(size=(c, CH, 12, 2))) * 10 ** (-1.25) / math.sqrt(2)
        out.append(torch.view_as_complex(receive((x, a, torch.zeros(c, CH), n, skew[:c], 0.), torch.tensor(R), hw.z, 1, .24, BW, NB, seed * 100 + k, ns, 0., hw).contiguous()).numpy())
    return np.concatenate(out, 1)                              # [cell, ping, band, row]
def steer(R, z):
    v = np.sin(ANG - TILT); d = np.sqrt(R * R + z ** 2 - 2 * R * v[:, None] * z) - R; return np.exp(-1j * K1[:, None, None] * d) / np.sqrt(len(z))
def lock(q, W, z):                                             # per-ping rigid lock on the scene itself: 2 shifts + twist
    A = np.stack([np.cos(ANG), np.sin(ANG)], -1); s = np.zeros(3); out = np.empty((q.shape[0], NP, NB, len(ANG)), complex); ref = None; nm = np.einsum("bar->ba", np.abs(W) ** 2); Wc = W.conj()
    for p in range(NP):
        for it in range(3 if p else 1):
            rmp = np.exp(-1j * K1[:, None] * z * s[2]); ph = np.exp(-2j * K1[:, None] * (A @ s[:2])); e = q[:, p] * rmp; Y = np.einsum("cbr,bar->cba", e, Wc) * ph
            if ref is None: break
            dz = np.einsum("cbr,bar->cba", e * (-1j * K1[:, None] * z), Wc) * ph
            J = np.stack([(-2j * K1[:, None] * A[:, 0] * Y), (-2j * K1[:, None] * A[:, 1] * Y), dz], -1).reshape(-1, 3)
            if it == 0: g = np.angle((Y * ref.conj()).sum(0)); w = np.abs((Y * ref.conj()).sum(0)); G = 2 * K1[:, None, None] * A; s[:2] += np.linalg.solve(np.einsum("ba,bai,baj->ij", w, G, G), np.einsum("ba,bai,ba->i", w, G, g)); continue
            d = (ref - Y).reshape(-1); wt = 1 / (1 + np.abs(d) ** 2 / (4 * np.median(np.abs(d) ** 2) + 1e-30)); s += np.linalg.solve((J.conj().T * wt @ J).real + 1e-12 * np.eye(3), (J.conj().T * wt @ d).real)
        rmp = np.exp(-1j * K1[:, None] * z * s[2]); ph = np.exp(-2j * K1[:, None] * (A @ s[:2])); Y = np.einsum("cbr,bar->cba", q[:, p] * rmp, Wc) * ph; out[:, p] = Y; ref = Y.copy() if ref is None else ref + (Y - ref) / min(p + 1, 60)
    return out
def background(y, tau, gate):                                  # y [ping, band, angle]; gate: stop learning where something new sits
    n = int(tau * PRF); bg = y[:40].mean(0); var = (np.abs(y[:40] - bg) ** 2).mean((0, 1)); R = np.empty((NP, len(ANG)))
    for p in range(NP):
        d = np.abs(y[p] - bg) ** 2; e = d.mean(0); R[p] = e; a = np.full(len(ANG), 1 / min(p + 1, n) if p > 40 else 1 / 40)
        if gate and p > 40: a = np.where(e > 6 * var, a * .02, a)
        bg = bg + a * (y[p] - bg); var = var + np.where(e > 6 * var, .02, 1) / min(p + 1, n) * (e - var) if p > 40 else var
    return R
def learned(y):                                                # learn how each direction normally flickers (first 20 s), then whiten
    t = y[:400]; m = t.mean(0); R = np.empty((NP, len(ANG))); d = y - m
    for a in range(len(ANG)): S = np.einsum("pb,pc->bc", d[:400, :, a], d[:400, :, a].conj()) / 400; S = S + (.05 * np.trace(S).real / NB + 1e-9) * np.eye(NB); R[:, a] = np.einsum("pb,bc,pc->p", d[:, :, a].conj(), np.linalg.inv(S), d[:, :, a]).real
    return R
METH = ["phase, 1.5 s background", "phase, 30 s background", "phase, 30 s, frozen where a target sits", "phase, learned flicker per direction", "picture minus average picture (30 s, frozen)"]
def process(q, W, z):
    y = lock(q, W, z)[FC]; a = np.abs(np.einsum("pbr,bar->pba", q[FC], W.conj())).astype(complex); k = np.ones(10) / 10
    o = [background(y, 1.5, False), background(y, 30, False), background(y, 30, True), learned(y), background(a, 30, True)]; return [np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, r) for r in o]
def scene(a):
    sway, twist, weed, seed = a; rng = np.random.default_rng(seed); R0 = 10.; D = 4.; R = R0 + (np.arange(CELLS) - FC) * .05; z = torch.tensor(geometry(12, 120)); zn = z.numpy(); W = steer(R0, zn)
    skew = phasor(torch.tensor(rng.normal(size=12)) * math.radians(3)).expand(CELLS, CH, 12, 2); n = 64; S = slow(rng, (3,), .15, .8) * sway * 1e-3; ro, ya = (slow(rng, (2,), .1, .5) * math.radians(twist) / 1.4).T
    x = rng.normal(size=(CELLS, 2 * n)) * R0 * .02; h = np.full((CELLS, 2 * n), D) + rng.normal(size=(CELLS, 2 * n)) * .01; h[:, n:] = D - rng.uniform(0, 1.2, (CELLS, n)); r = R[:, None] + rng.uniform(-.006, .006, x.shape); y = np.sqrt(r ** 2 - x ** 2 - h ** 2)
    P = np.stack([x, y, h], -1); X = np.broadcast_to(P[:, None], (CELLS, NP, 2 * n, 3)).copy()
    stem = rng.integers(0, 40, (CELLS, n)); w0 = 2 * np.pi * rng.uniform(.3, 1., 40); p0 = rng.uniform(0, 6.28, 40); th = rng.normal(size=40) * .5; H = np.clip((D - h[:, n:]) / 1.2, .1, 1) * weed * 1e-3
    o = np.sin(w0[None] * T[:, None] + p0[None])[:, stem].transpose(1, 0, 2) * H[:, None]; X[:, :, n:, 1] += o * np.cos(th[stem])[:, None]; X[:, :, n:, 0] += o * np.sin(th[stem])[:, None]
    X = np.stack([turn(X[c] - S[:, None], ro, ya) for c in range(CELLS)]); ph = rng.uniform(0, 6.283, (CELLS, 2 * n)); amp = np.stack([np.cos(ph), np.sin(ph)], -1) / 8
    q = fire(X, amp, R, z, seed, skew, 1., 20.); hf = rng.uniform(.35, 1.); dt = D - hf; out = {"empty": [np.array([r_[s:s + 20][:, OK].max(1).mean() for s in range(400, NP, 20)]) for r_ in process(q, W, zn)]}
    v = np.where((T > 22) & (T < 25), T - 25, np.where(T > 30, T - 30, np.where(T <= 22, -3., 0.))) * np.where(T > 30, .4, .12); on = (T > 22) & (T < 34)
    for frz in (0., .3):
        base = np.array([0., math.sqrt(R0 ** 2 - dt ** 2), dt]); tang = np.array([.3, -dt / R0, math.sqrt(1 - (dt / R0) ** 2)]) * np.array([1., .6, .0]); u = np.array([1., 0, 0]) * .8 + tang * .0
        x = base + v[:, None] * u * .25 + slow(rng, (3,), .5, 2.) * (frz / 1000 + .003 * ((T < 25) | (T > 30)))[:, None] / 1.7
        fq = fire(turn((x - S)[:, None], ro, ya)[None], np.array([[[.15, 0.]]]), [R0], z, seed, skew[:1], 0., 20.)[0] * on[:, None, None]
        for ts in (-45, -55):
            qq = q.copy(); qq[FC] += fq * 10 ** ((ts + 55) / 20); rs = process(qq, W, zn); i = np.abs(R0 * np.sin(ANG) - dt) < .25
            out[f"{ts} dB fish, " + ("truly motionless" if frz == 0 else "0.3 mm gill/fin motion")] = [np.array([[r_[s:s + 20][:, i].max(1).mean(), r_[s:s + 20][:, OK & ~i].max(1).mean()] for s in range(500, 600, 20)]) for r_ in rs]
    return a, out
OK = (10 * np.sin(ANG) > .5) & (10 * np.sin(ANG) < 3.8)
COND = {"calm: 0.2 mm sway, weeds still": (.2, .02, 0.), "1 mm sway + 0.2 deg twist, weeds still": (1., .2, 0.), "0.2 mm sway, weeds wave 2 mm": (.2, .02, 2.), "0.2 mm sway, weeds wave 10 mm": (.2, .02, 10.), "everything: 1 mm, 0.2 deg, weeds 10 mm": (1., .2, 10.)}
if __name__ == "__main__":
    import torch.multiprocessing as mp
    if sys.argv[1] == "check":
        for c in ((0., 0., 0.), (1., .2, 0.), (.2, .02, 10.)):
            t = time.time(); a, o = scene((*c, 3)); print(c, round(time.time() - t, 1), "s", {k: [f"{10 * math.log10(np.median(v if v.ndim == 1 else v[:, 0])):.1f}" for v in vs] for k, vs in o.items()}, flush=True)
        sys.exit()
    Wk, N = int(sys.argv[1]), int(sys.argv[2]); t = time.time(); jobs = [(*c, 7000 + k) for c in COND.values() for k in range(N)]
    with mp.get_context("spawn").Pool(Wk) as p: res = p.map(scene, jobs, chunksize=2)
    by = {}; [by.setdefault(a[:3], []).append(o) for a, o in res]; calm = by[COND["calm: 0.2 mm sway, weeds still"]]; OUT = {}
    print(f"{FREQ / 1e3:.0f} kHz, {len(jobs)} scenes of 40 s, {time.time() - t:.0f} s of computing")
    for name, c in COND.items():
        L = by[c]; h = N // 2; print("\n==", name); OUT[name] = {}
        for m, mn in enumerate(METH):
            fa = np.concatenate([o["empty"][m] for o in L[h:]]); t0 = np.quantile(np.concatenate([o["empty"][m] for o in calm[:h]]), .99); t1 = np.quantile(np.concatenate([o["empty"][m] for o in L[:h]]), .99); r = {"false, threshold set in calm water": round(100 * float((fa > t0).mean()), 1), "false, threshold set here": round(100 * float((fa > t1).mean()), 1)}
            for k in L[0]:
                if k != "empty": r[k] = round(100 * float(np.mean([(o[k][m][:, 0] > t1) & (o[k][m][:, 0] > o[k][m][:, 1]) for o in L[h:]])), 1)
            OUT[name][mn] = r; print(f"   {mn:44s}", r, flush=True)
    Path(__file__).with_name(f"results_pause_{FREQ / 1e3:.0f}k.json").write_text(json.dumps(OUT, indent=1))
