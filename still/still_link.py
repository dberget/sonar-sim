"""Still-platform (ice) sonar on the calibrated link model. Uses lake3d/chirp/link/aperture unchanged.
Question: from a pole fixed to the ice, can a barely moving fish inside weeds be found by removing everything that does not move?
Scene per range cell: 64 bed points + 64 weed points (0-1.2 m above the bed), same RMS as the bed (as in mapping/mud.py); calibrated echo levels,
receiver noise, coupling, gain/timing errors. Motion per ping: pole sway (3 axes), weeds, fish. float64 on CPU: phase matters."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "arrays"))
import numpy as np, torch
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
from lake3d import C, F, TILT, mul, phasor
from chirp import receive, bands
from aperture import geometry
from link import Array, Budget
BW, NB, PRF, NP = 150000, 5, 20.0, 48
ANG = np.deg2rad(np.arange(2, 60.01, .5))
COVER = float(os.environ.get('COVER_DB', 0)); TARGETS = tuple(float(v) for v in os.environ.get('TARGETS', '-45,-55').split(','))   # cover loudness relative to the bed; fish target strengths

def slow(rng, n, shape, hz=.5):                      # smooth random motion, unit RMS, ~hz
    t = np.arange(n) / PRF; f = hz * (.3 + 1.4 * rng.random((6, *shape))); p = 2 * np.pi * rng.random((6, *shape)); a = rng.normal(size=(6, *shape))
    x = (a[:, None] * np.sin(2 * np.pi * f[:, None] * t.reshape(1, -1, *([1] * len(shape))) + p[:, None])).sum(0)
    return x / np.sqrt((a ** 2).sum(0) / 2)

def points(rng, R, depth, cells):                    # [cell, point, xyz], amplitudes relative to the calibrated bed
    n = 64; x = rng.normal(size=(cells, 2 * n)) * R[:, None] * .02; dr = rng.uniform(-.00625, .00625, (cells, 2 * n)); r = R[:, None] + dr
    h = np.full((cells, 2 * n), depth); h[:, :n] += rng.normal(size=(cells, n)) * .01; h[:, n:] -= rng.uniform(0, 1.2, (cells, n))
    y = np.sqrt(np.maximum(r ** 2 - x ** 2 - h ** 2, .01)); return np.stack([x, y, h], -1)

def fire(xyz, amp, r, z, hw, seed, skew, noise_scale):  # xyz [cell*ping, point, 3]
    c, n = len(r), xyz.shape[0] // len(r); rng = np.random.default_rng(seed)
    noise = torch.tensor(rng.normal(size=(c, n, 12, 2))) * 10 ** (-25 / 20) / math.sqrt(2)
    d = (torch.tensor(xyz), torch.tensor(amp), torch.zeros(c, n), noise, skew, 0.0)
    q = receive(d, r, hw.z, 1, .24, BW, NB, seed, noise_scale, 0.0, hw)   # [cell, ping, band, row, IQ]
    return torch.view_as_complex(q.contiguous()).numpy()

def steer(R, z):
    v = np.sin(ANG - TILT); dl = np.sqrt(R * R + z ** 2 - 2 * R * v[:, None] * z) - R; f = bands(BW, NB, torch.zeros(1)).numpy()
    return np.exp(-2j * np.pi * f[:, None, None] * dl / C) / np.sqrt(len(z))        # band, angle, row

def steady(Y):                                       # Y [cell, ping, band, angle]. Track sway from the scene itself, ping by ping.
    f = bands(BW, NB, torch.zeros(1)).numpy(); k = 4 * np.pi * f / C; A = np.stack([np.cos(ANG), np.sin(ANG)], -1)
    ref = Y[:, 0].copy(); s = np.zeros(2); out = Y.copy(); sv = np.zeros(2)
    for p in range(1, Y.shape[1]):
        s = s + sv
        for _ in range(4):
            y = Y[:, p] * np.exp(-1j * k[:, None] * (A @ s)); c = (y * ref.conj()).sum(0); w = np.abs(c); G = k[:, None, None] * A; ph = np.angle(c)
            M = np.einsum("ba,bai,baj->ij", w, G, G); s = s + np.linalg.solve(M + 1e-9 * np.trace(M) * np.eye(2), np.einsum("ba,bai,ba->i", w, G, ph))
        y = Y[:, p] * np.exp(-1j * k[:, None] * (A @ s)); out[:, p] = y; sv = .0 * sv; ref = ref + (y - ref) / min(p + 1, 16)
    return out

def maps(q, W, cell):                                # four processors -> power vs angle in the fish's range cell
    Y = np.einsum("cpbr,bar->cpba", q, W.conj()); o = {}; y = Y[cell]
    o["normal picture"] = (np.abs(y) ** 2).mean((0, 1)); m = np.sqrt((np.abs(y) ** 2).mean(1)); o["picture minus average picture"] = ((m - m.mean(0)) ** 2).mean(0)
    o["phase subtraction"] = (np.abs(y - y.mean(0)) ** 2).mean((0, 1)); s = steady(Y)[cell]; o["phase subtraction, self-steadied"] = (np.abs(s - s.mean(0)) ** 2).mean((0, 1)); return o

FISH = {"4 mm body motion": (4, 0), "1 mm body motion": (1, 0), "0.2 mm (almost frozen)": (.2, 0), "drifting 2 cm/s": (1, .02)}
def scene(a):
    R0, watts, sway, weed, seed = a; rng = np.random.default_rng(seed); cells = 5; fc = 2; R = R0 + (np.arange(cells) - fc) * .05; depth = min(4.0, R0 * .45)
    r = torch.tensor(R); z = torch.tensor(geometry(12, 120)); b = Budget("A", watts=watts, temp=3); hw = Array(b, z, 1, seed + 31000, list(R), NP, BW)
    skew = phasor(torch.tensor(rng.normal(size=12)) * math.radians(3)).expand(cells, NP, 12, 2)
    P = points(rng, R, depth, cells); ph = rng.uniform(0, 2 * np.pi, P.shape[:2]); g = np.where(np.arange(128) < 64, 1., 10 ** (COVER / 20)) * .15 / math.sqrt(64)
    amp = np.stack([g * np.cos(ph), g * np.sin(ph)], -1) / .15 * 1.0    # bed RMS 1 = the calibrated bed level used in link.py
    amp = amp * 10 ** (-0 / 20)
    S = slow(rng, NP, (3,)) * sway * 1e-3; V = slow(rng, NP, (cells, 64, 3), .4) * weed * 1e-3
    Q = np.broadcast_to(P[:, None], (cells, NP, 128, 3)).copy(); Q[:, :, 64:] += np.moveaxis(V, 0, 1); Q -= S[None, :, None]
    AM = np.broadcast_to(amp[:, None], (cells, NP, 128, 2)).reshape(-1, 128, 2).copy()
    clutter = fire(Q.reshape(-1, 128, 3), AM, r, z, hw, seed, skew, 1.0)          # includes receiver noise
    hf = rng.uniform(.3, 1.0); W = steer(R0, z.numpy()); out = []; truth = depth - hf
    E = maps(clutter, W, fc); out.append(("empty", None, {k: v for k, v in E.items()}))
    for name, (mm, v) in FISH.items():
        hx = np.array([0, math.sqrt(R0 ** 2 - truth ** 2), truth]); t = np.arange(NP) / PRF; d = rng.normal(size=3); d /= np.linalg.norm(d)
        x = hx + slow(rng, NP, (3,), 1.2) * mm * 1e-3 / math.sqrt(3) + d * (v * (t - t.mean()))[:, None] - S
        X = np.broadcast_to(x[None, :, None], (1, NP, 1, 3)).reshape(-1, 1, 3).copy(); hw1 = Array(b, z, 1, seed + 31000, [R0], NP, BW)
        f1 = fire(X, np.tile([[[.15, 0.]]], (NP, 1, 1)), r[fc:fc + 1], z, hw1, seed, skew[:1], 0.0)
        for ts in TARGETS:
            q = clutter.copy(); q[fc] += f1[0] * 10 ** ((ts + 55) / 20); out.append((name, ts, maps(q, W, fc)))
    return a, truth, out

def peak(P, R0):                                     # strongest spot between the surface and 0.2 m above the (known) bottom, for every method alike
    d = R0 * np.sin(ANG); ok = (d > .3) & (d < min(4.0, R0 * .45) - .2); p = np.where(ok, P, 0); i = int(p.argmax()); return float(p[i]), float(d[i])
METH = ["normal picture", "picture minus average picture", "phase subtraction", "phase subtraction, self-steadied"]
def small(a):                                        # keep only peaks so results travel cheaply between processes
    a, truth, out = scene(a); return a, truth, [(n, ts, {m: peak(P[m], a[0]) for m in METH}) for n, ts, P in out]
def table(res):
    by = {}
    for a, truth, out in res: by.setdefault(a[:4], []).append((a[4], truth, out))
    rows = []
    for cond, L in sorted(by.items()):
        L.sort(key=lambda x: x[0]); h = len(L) // 2; row = dict(range_m=cond[0], watts=cond[1], sway_mm=cond[2], weeds_mm=cond[3], scenes=len(L) - h)
        for m in METH:
            e = np.array([x[2][0][2][m][0] for x in L]); th = np.quantile(e[:h], .98); row[m] = {"false_alarm_pct": round(100 * float((e[h:] > th).mean()), 1)}
            for j, (n, ts, _) in enumerate(L[0][2]):
                if n == "empty": continue
                hit = [x[2][j][2][m][0] > th and abs(x[2][j][2][m][1] - x[1]) < .2 for x in L[h:]]; row[m][f"{n}, {ts} dB"] = round(100 * float(np.mean(hit)), 1)
        rows.append(row)
    return rows
if __name__ == "__main__":
    import torch.multiprocessing as mp
    if sys.argv[1] == "check":
        t = time.time(); a, truth, o = scene((10., 20., 0., 0., 1)); print("one scene", round(time.time() - t, 1), "s")
        db = lambda x: round(10 * math.log10(max(float(x), 1e-30)), 1)
        e = o[0][2]; print("all still, empty. median power dB:", {m: db(np.median(e[m])) for m in METH}); print("receiver noise expected dB:", db(10 ** -2.5 * 5 * .98))
        for n, ts, P in o[1:]: print(f"{n:24s} {ts}", {m: (db(peak(P[m], 10.)[0]), "ok" if abs(peak(P[m], 10.)[1] - truth) < .2 else "wrong depth") for m in METH})
        for sw in (.2, 1.):
            e = scene((10., 20., sw, 0., 1))[2][0][2]; print(f"sway {sw} mm, empty:", {m: db(e[m].max()) for m in METH})
        sys.exit()
    W, N = int(sys.argv[1]), int(sys.argv[2]); t = time.time(); out = Path(__file__).with_name("results_still_link.json")
    jobs = [(R, 20., s, w, 5000 + k) for R in (10., 20.) for s in (.05, .2, 1.) for w in (0., .2, 1.) for k in range(N)]
    with mp.get_context("spawn").Pool(W) as p: res = p.map(small, jobs, chunksize=4)
    rows = table(res); out.write_text(json.dumps(rows, indent=1)); print(len(jobs), "scenes", round(time.time() - t), "s")
    for r in rows:
        print(f"\n== {r['range_m']:.0f} m, pole sway {r['sway_mm']} mm, weeds moving {r['weeds_mm']} mm ({r['scenes']} test scenes)")
        for m in METH: print(f"   {m:34s}", r[m])
