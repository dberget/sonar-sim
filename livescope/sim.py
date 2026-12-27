"""Simulates one LVS34 ping, element by element, and draws its forward screen.
Every echo is summed over all 156 elements at true distances, so the near field, side lobes and the mirror-image lobe are real results, not assumptions.
Each array sends a broadband pulse through fixed 90 degree wiring and listens through the same wiring. Pitch then tells angle: a matched filter per angle picks out that angle's pitches.
The rival idea (every element on its own channel) is in compare.py.
Guesses: flat transmit spectrum, both sides of an array pinged in turn, fish and mud loudness, noise level, how loudness becomes color.
Usage: python sim.py <seed>   (4 threads at most)"""
import math, os, sys, time
import numpy as np
import torch
import unit as U  # noqa

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
C, N, D = U.C, U.N, U.D
FS = 640e3; FC = 815e3; K = 200            # complex samples per second, middle pitch, samples kept around each echo (312 us)
FB = (np.fft.fftfreq(K) * FS); FR = FC + FB  # pitches simulated
FT = .3048
UP = math.radians(5.0)                     # the fan's top edge above level, read from the edge lines on the real screen
MID = U.HALF_FAN - UP                      # so the fan's middle points 62.5 degrees below level


def absorb(f): return .22e-6 * (f / 1e3) ** 2 / 8.686   # nepers per metre, fresh water


def band_shape(f):                         # flat inside the stated band, soft edges
    return np.clip((f - (U.F0 - 15e3)) / 30e3, 0, 1) * np.clip(((U.F1 + 15e3) - f) / 30e3, 0, 1)


def taps(x, z, f, tilt):                   # sound pressure from each of the 4 wiring groups at points (x forward, z down); returns 4 x points x pitches
    a = MID - tilt                         # the array's straight-ahead, below level
    e = (torch.arange(N, dtype=torch.float64) - (N - 1) / 2) * D; ex, ez = -math.sin(a) * e, math.cos(a) * e
    r0 = torch.hypot(x, z); d = torch.hypot(x[:, None] - ex, z[:, None] - ez) - r0[:, None]   # points x elements
    k0 = 2 * math.pi * f[0] / C; dk = 2 * math.pi * (f[1] - f[0]) / C
    ph = torch.polar(torch.ones_like(d), -k0 * d).to(torch.complex64); st = torch.polar(torch.ones_like(d), -dk * d).to(torch.complex64); out = torch.empty(4, len(x), len(f), dtype=torch.complex64); g = [torch.arange(q, N, 4) for q in range(4)]
    for i in range(len(f)):
        for q in range(4): out[q, :, i] = ph[:, g[q]].sum(1)
        ph = ph * st
    off = torch.atan2(z, x) - a; s = torch.sinc(torch.tensor(f, dtype=torch.float64)[None] * U.FILL * D / C * torch.sin(off)[:, None]).to(torch.float32)
    return out * s / N


def side(T, sg): return T[0] + sg * 1j * T[1] - T[2] - sg * 1j * T[3]   # 90 degrees per element, one way round or the other


def echoes(P, A, rmax, chunk=1500, bounce=0., floor=3.84, together=True):
    """P: points (across, forward, down) in metres from the unit. A: signed strengths. Returns per array and side the recorded echo, complex, at FS.
    bounce: also adds sound that goes out bottom, then surface, then target, and straight back (and the reverse), at this strength; floor is the bottom's depth below the unit, which hangs 1 ft under the surface.
    together: in that bounce, all three arrays send at once, so one array can hear another's sound; False means each hears only its own."""
    o = np.argsort(FR); f = FR[o]; n = int(rmax * 2 / C * FS) + 2 * K; P = torch.as_tensor(P, dtype=torch.float64); A = torch.as_tensor(A, dtype=torch.float32)
    rho = P.norm(dim=1); P, A, rho = P[rho < rmax], A[rho < rmax], rho[rho < rmax]; across = torch.asin(P[:, 0] / rho); F = torch.tensor(f, dtype=torch.float64)
    Y = torch.zeros(3, 2, n, dtype=torch.complex64); bs = torch.tensor(band_shape(f), dtype=torch.float64); al = torch.tensor(absorb(f)); inv = torch.tensor(np.argsort(o))
    for c0 in range(0, len(P), chunk):
        p, a, r, ac = P[c0:c0 + chunk], A[c0:c0 + chunk], rho[c0:c0 + chunk], across[c0:c0 + chunk]
        t = 2 * r / C * FS; i0 = torch.floor(t).long(); fr = (t - i0) / FS
        common = torch.polar(bs * torch.exp(-2 * r[:, None] * al) * torch.sinc(F * U.WIDE / C * torch.sin(ac)[:, None]) ** 2 * F / FC, -2 * math.pi * ((F - FC) * fr[:, None] + FC * 2 * r[:, None] / C)).to(torch.complex64) * (a / r.float() ** 2)[:, None]
        x, z = torch.hypot(p[:, 0], p[:, 1]) * torch.sign(p[:, 1]), p[:, 2]; TT = [taps(x, z, f, tl) for tl in U.TILT]
        if bounce:                         # two mirror reflections just slide the unit straight up by twice the water depth
            z2 = z + 2 * (floor + FT); r2 = torch.hypot(x, z2); t2 = (r + r2) / C * FS; i2 = torch.floor(t2).long(); f2 = (t2 - i2) / FS; B = [taps(x, z2, f, tl) for tl in U.TILT]; out = torch.stack([torch.stack([side(b, g) for g in (1, -1)]) for b in B])
            com2 = torch.polar(bs * torch.exp(-(r + r2)[:, None] * al) * torch.sinc(F * U.WIDE / C * torch.sin(ac)[:, None]) ** 2 * F / FC, -2 * math.pi * ((F - FC) * f2[:, None] + FC * (r + r2)[:, None] / C)).to(torch.complex64) * (-2 * bounce * a / r.float() / r2.float())[:, None]
        for j, T in enumerate(TT):
            for s, sg in enumerate((1, -1)):
                H = side(T, sg) ** 2 * common; h = torch.fft.ifft(H[:, inv], dim=1); h = torch.roll(h, K // 2, 1)
                idx = i0[:, None] + torch.arange(K)[None]; Y[j, s].index_add_(0, idx.reshape(-1).clamp(max=n - 1), h.reshape(-1))
                if bounce:
                    H = side(T, sg) * (out[:, s].sum(0) if together else out[j, s]) * com2; h = torch.roll(torch.fft.ifft(H[:, inv], dim=1), K // 2, 1); idx = i2[:, None] + torch.arange(K)[None]; Y[j, s].index_add_(0, idx.reshape(-1).clamp(max=n - 1), h.reshape(-1))
    return Y                               # an echo from range r sits at sample 2 r / C * FS + K/2


def picture(Y, rr, th, noise=0., seed=0, win=1.):
    """Loudness (power) on a grid of range rr (m) and angle below level th (radians). win stretches (>1) or shortens the listening window from the matched length."""
    g = torch.Generator().manual_seed(seed); Y = Y + noise * torch.randn(Y.shape, dtype=torch.complex64, generator=g); o = np.argsort(FR); f = FR[o]; inv = torch.tensor(np.argsort(o)); n = Y.shape[-1]; out = np.zeros((len(rr), len(th)), np.float32); far = 30.
    j, s = U.who(MID - th); i = torch.as_tensor(np.rint(2 * rr / C * FS).astype(int)); seg = i[:, None] + torch.arange(K)[None]
    for jj in range(3):
        for si, sg in enumerate((1, -1)):
            m = np.nonzero((j == jj) & (s == sg))[0]
            if not len(m): continue
            X = torch.fft.fft(torch.roll(Y[jj, si][seg.clamp(max=n - 1)], -(K // 2), 1), dim=1)[:, torch.tensor(o)]     # ranges x pitches
            T = taps(torch.tensor(far * np.cos(th[m])), torch.tensor(far * np.sin(th[m])), f, U.TILT[jj]); W = side(T, sg) ** 2 * torch.tensor(band_shape(f), dtype=torch.float32)
            if win != 1.:
                w = torch.fft.ifft(W[:, inv], dim=1); q = torch.tensor(np.fft.fftfreq(K) * K); w = w * torch.exp(-.5 * (q / (K * .11 * win)) ** 2); W = torch.fft.fft(w, dim=1)[:, torch.tensor(o)]
            W = W / W.abs().pow(2).sum(1, keepdim=True).sqrt(); out[:, m] = (X @ W.conj().T).abs().pow(2).numpy()
    return out


def lake(seed, slope=.03, depth=12.6 * FT, rmax=26., fish=True, mud=0.):
    """Mud bottom, a school of small fish and two stumps. Distances in metres from the unit; the bottom starts 12.6 ft below it, as on the real screens."""
    g = np.random.default_rng(seed); n = 60000; R = np.sqrt(g.uniform(0, 1, n)) * 0; y = np.concatenate([g.uniform(-4, 6, n // 3), np.exp(g.uniform(math.log(2.), math.log(rmax), n - n // 3))]); x = g.uniform(-.28, .28, n) * np.hypot(y, depth)
    dens = np.where((y > -4) & (y < 6), (n / 3) / 10, 0) + np.where(y > 2, (2 * n / 3) / math.log(rmax / 2.) / np.maximum(y, 2), 0); area = .56 * np.hypot(y, depth) / dens
    z = depth + slope * y + g.normal(0, .01, n); r = np.sqrt(x * x + y * y + z * z); gr = np.clip((z - slope * y) / r, .01, 1); a = g.normal(0, 1, n) * np.sqrt(area) * gr * .05   # Lambert's law, about -26 dB per square metre: guess
    if mud: q = g.exponential(mud, n); z = z + np.where(g.uniform(0, 1, n) < .5, q, 0)   # half the echo strength comes from inside the mud, fading with depth
    P, A = [np.stack([x, y, z], 1)], [a]
    if fish:
        m = 260; P.append(np.stack([g.normal(0, .3, m), g.normal(5.8, .5, m), g.normal(2.3, .22, m)], 1)); A.append(g.choice([-1, 1], m) * .006)
        for yy, h in ((8.8, .8), (12.5, .9)): m = 400; P.append(np.stack([g.normal(0, .05, m), yy + g.normal(0, .05, m), depth + slope * yy - g.uniform(0, h, m)], 1)); A.append(g.normal(0, .004, m))
    return np.concatenate(P), np.concatenate(A)


if __name__ == '__main__':
    import resource
    t0 = time.time(); sd = int(sys.argv[1]); kind = 'steered'; os.makedirs('results', exist_ok=True); f = f'results/ping_{kind}_{sd}.npz'
    # check: one point at a known place must come out at that place
    rr = np.arange(.5, 26, .02); th = np.deg2rad(np.arange(-5, 130, .1))
    for dep in (5., 12., 25., 35., 50., 75., 110.):
        p = np.deg2rad(dep); Q = np.array([[0, 12 * math.cos(p), 12 * math.sin(p)]]); I = picture(echoes(Q, np.ones(1), 26.), np.arange(11.5, 12.5, .01), th); i, k = np.unravel_index(I.argmax(), I.shape); v = I[i] / I[i].max(); w = I[:, k] / I.max(); print(f'point at {dep:5.1f} deg, 12 m: seen at {np.rad2deg(th[k]):6.1f} deg, {11.5 + i * .01:.2f} m; width {(v > .5).sum() * .1:.1f} deg, {(w > .5).sum() * 1:.0f} cm', flush=True)
    P, A = lake(sd); Y = echoes(P, A, 26.); np.savez_compressed(f, Y=Y.numpy()); print('saved', f, round(time.time() - t0), 's, peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), 'GB')
