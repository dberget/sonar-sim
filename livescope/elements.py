"""Simulates any unit in builds/*.json, every element as its own piece: its own spot, size and facing, for sending and for receiving. The signal scheme is separate from the build.
steered: each strip's elements are wired in 4 phases, 90 degrees apart; pitch sets the angle. phased: every element is its own channel; one wide ping goes out and each picture point is focused in software.
Usage: python elements.py checks | python elements.py lake <build> <scheme> <lake number> <aim in degrees below level>"""
import json, math, os, sys, time
import numpy as np
import torch
import sim as S, unit as U

torch.set_num_threads(int(os.environ.get('THREADS', 4))); C = U.C; pi = math.pi; CC = torch.complex64; D = torch.float64
RR = np.arange(1., 45., .02); TH = np.deg2rad(np.arange(-5, 130.01, .1))


class Unit:
    def __init__(self, name, aim):
        B = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'builds', name + '.json'))); E = B['elements']; g = lambda k, E=E: torch.tensor([e[k] for e in E], dtype=D); a = math.radians(aim); R = torch.tensor([[1., 0, 0], [0, math.sin(a), -math.cos(a)], [0, math.cos(a), math.sin(a)]], dtype=D)   # housing -> water: its down goes to 'aim' below level
        turn = lambda v: v @ R; self.aim = a; self.pos, self.ahead, self.along = turn(g('pos') / 1e3), turn(g('ahead')), turn(g('along')); self.wa, self.wc = g('size_along') / 1e3, g('size_across') / 1e3; names = [e['array'] for e in E]; self.arrays = list(dict.fromkeys(names)); self.n = len(E) // len(self.arrays); self.mid = self.pos.reshape(len(self.arrays), self.n, 3).mean(1); self.f0, self.f1 = B['band_Hz']; w = self.f1 - self.f0 + 70e3
        self.fs = w; self.fc = (self.f0 + self.f1) / 2; s = B['sender']
        if s == 'same elements': i = self.n * (len(self.arrays) // 2) + self.n // 2; self.tx = [q[i:i + 1] for q in (self.pos, self.ahead, self.along, self.wa, self.wc)]
        else: self.tx = [turn(g('pos', [s]) / 1e3), turn(g('ahead', [s])), turn(g('along', [s])), g('size_along', [s]) / 1e3, g('size_across', [s]) / 1e3]
    def shape(self, f): e = 30e3 if self.f1 - self.f0 > 2e5 else 10e3; return torch.tensor(np.clip((f - self.f0 + e / 2) / e, 0, 1) * np.clip((self.f1 + e / 2 - f) / e, 0, 1), dtype=D)


def legs(P, el):                        # distance, and how far off each element's own straight-ahead each point is, both ways
    pos, ah, al, wa, wc = el; v = P[:, None] - pos[None]; d = v.norm(dim=2); ac = torch.linalg.cross(al, ah); return d, (v * al).sum(2) / d * wa / C, (v * ac).sum(2) / d * wc / C, ((v * ah).sum(2) / d > 0)


def own(sa, sc, front, f): return torch.sinc(sa * f) * torch.sinc(sc * f) * front      # one element's own beam at one pitch


def taps(u, P, f, ref):                 # summed over the elements of each strip and phase: points x strips x 4 x pitches. ref: distance the phase is measured from
    el = (u.pos, u.ahead, u.along, u.wa, u.wc); d, sa, sc, fr = legs(P, el); A = len(u.arrays); n = len(f); g = [own(sa, sc, fr, f[i]) / d for i in (0, n // 2, n - 1)]; t = np.linspace(0, 1, n); h = (n // 2) / (n - 1)
    c0 = g[0]; c2 = ((g[2] - g[0]) - (g[1] - g[0]) / h) / (1 - h); c1 = (g[2] - g[0]) - c2; c0, c1, c2 = (c.to(torch.float32) for c in (c0, c1, c2)); dd = d - ref[:, None]; ph = torch.polar(torch.ones_like(dd), -2 * pi * f[0] / C * dd).to(CC); st = torch.polar(torch.ones_like(dd), -2 * pi * (f[1] - f[0]) / C * dd).to(CC); out = torch.empty(len(P), A, 4, n, dtype=CC)
    for i in range(n): out[..., i] = (ph * (c0 + c1 * float(t[i]) + c2 * float(t[i] ** 2))).reshape(len(P), A, u.n // 4, 4).sum(2); ph = ph * st
    return out / u.n                    # the element's own beam is followed through the band by a curve through 3 pitches (checked below)


def side(T, sg): return T[..., 0, :] + sg * 1j * T[..., 1, :] - T[..., 2, :] - sg * 1j * T[..., 3, :]


def put(Y, i0, h): k = h.shape[-1]; idx = i0[..., None] + torch.arange(k); ok = (idx >= 0) & (idx < Y.shape[-1]); Y.index_add_(0, idx[ok], h[ok])


def steered(u, P, A, rmax, K=None, chunk=1200):
    K = K or int(round(312e-6 * u.fs / 8)) * 8; fb = np.fft.fftfreq(K) * u.fs; o = np.argsort(fb); f = u.fc + fb[o]; inv = torch.tensor(np.argsort(o)); F = torch.tensor(f, dtype=D); n = int(2 * rmax / C * u.fs) + 2 * K; Y = torch.zeros(len(u.arrays), 2, n, dtype=CC); bs = u.shape(f); al = torch.tensor(S.absorb(f))
    for c in range(0, len(P), chunk):
        p, a = P[c:c + chunk], A[c:c + chunk]; r = p.norm(dim=1); T = taps(u, p, f, r)
        for j in range(len(u.arrays)):
            L = (p - u.mid[j]).norm(dim=1); t = 2 * L / C * u.fs; i0 = t.floor().long(); fr = (t - i0) / u.fs; com = torch.polar(bs * torch.exp(-2 * L[:, None] * al) * F / u.fc, -2 * pi * ((F - u.fc) * fr[:, None] + u.fc * 2 * L[:, None] / C) - 2 * pi * F * 2 * (r - L)[:, None] / C).to(CC) * a[:, None].to(torch.float32)
            for s, sg in enumerate((1, -1)): put(Y[j, s], i0, torch.roll(torch.fft.ifft((side(T[:, j], sg) ** 2 * com)[:, inv], dim=1), K // 2, 1))
    return dict(Y=Y, K=K)


def pic_steered(u, rec, rr=RR, th=TH):  # matched filter for each angle, each strip measured from its own middle
    Y, K = rec['Y'], rec['K']; fb = np.fft.fftfreq(K) * u.fs; o = np.argsort(fb); f = u.fc + fb[o]; n = Y.shape[-1]; out = np.zeros((len(rr), len(th)), np.float32); j, s = U.who(u.aim - th); order = [2, 1, 0] if len(u.arrays) == 3 else [0]; far = 30.
    o_ = torch.tensor(o); ahead = u.ahead.reshape(len(u.arrays), u.n, 3)[:, 0]; tilt = torch.atan2(ahead[:, 2], ahead[:, 1]) - u.aim                     # each strip's straight-ahead against the fan's middle
    which = [int(torch.argmin((tilt + t).abs())) for t in U.TILT]
    st, sr = th[1] - th[0], rr[1] - rr[0]
    for jj in range(3):
        q = which[jj]; mid = u.mid[q].numpy()
        for sg in (1, -1):
            m = np.nonzero((j == jj) & (s == -sg))[0]                         # element numbers run toward the surface, so phases rising one way look the other
            if not len(m): continue
            t = th[m[0]] + st * np.arange(-25, len(m) + 25); dr = torch.tensor(np.stack([0 * t, np.cos(t), np.sin(t)], 1)); W = side(taps(u, u.mid[q] + far * dr, f, torch.full((len(t),), far, dtype=D))[:, q], sg) ** 2 * u.shape(f).to(torch.float32); W = W / W.abs().pow(2).sum(1, keepdim=True).sqrt(); r1 = np.arange(rr[0] - .1, rr[-1] + .1 + sr, sr); loc = np.zeros((len(r1), len(t)), np.float32)
            for c in range(0, len(r1), 400): i = torch.tensor(np.rint(2 * r1[c:c + 400] / C * u.fs)).long(); X = torch.fft.fft(torch.roll(Y[q, 0 if sg == 1 else 1][(i[:, None] + torch.arange(K)).clamp(0, n - 1)], -(K // 2), 1), dim=1)[:, o_]; loc[c:c + 400] = (X @ W.conj().T).abs().pow(2).numpy()
            y = rr[:, None] * np.cos(th[m]) - mid[1]; z = rr[:, None] * np.sin(th[m]) - mid[2]; a = np.clip(np.rint((np.hypot(y, z) - r1[0]) / sr).astype(int), 0, len(r1) - 1); b = np.clip(np.rint((np.arctan2(z, y) - t[0] + (np.arctan2(z, y) < -pi / 2) * 2 * pi) / st).astype(int), 0, len(t) - 1); out[:, m] = loc[a, b]   # each strip sees a pixel from its own spot
    return out


def phased(u, P, A, rmax, K=48, chunk=400):   # one trace per element
    fb = np.fft.fftfreq(K) * u.fs; f = u.fc + fb; F = torch.tensor(f, dtype=D); n = int(2 * rmax / C * u.fs) + 2 * K; M = len(u.pos); Y = torch.zeros(M * n, dtype=CC); bs = u.shape(f) * F / u.fc; al = torch.tensor(S.absorb(f)); el = (u.pos, u.ahead, u.along, u.wa, u.wc); off = torch.arange(M) * n
    for c in range(0, len(P), chunk):
        p, a = P[c:c + chunk], A[c:c + chunk]; d1, s1, c1, f1 = legs(p, u.tx); d2, s2, c2, f2 = legs(p, el); t = (d1 + d2) / C * u.fs; i0 = t.floor().long(); fr = (t - i0) / u.fs; H = torch.empty(len(p), M, K, dtype=CC); ph = torch.polar(a[:, None] / d1 / d2, -2 * pi * u.fc * (d1 + d2) / C).to(CC)
        for i in range(K): H[..., i] = ph * torch.polar(own(s1, c1, f1, f[i]) * own(s2, c2, f2, f[i]) * torch.exp(-(d1 + d2) * al[i]) * bs[i], -2 * pi * fb[i] * fr).to(CC)
        h = torch.roll(torch.fft.ifft(H, dim=2), K // 2, 2); idx = (i0 + off)[..., None] + torch.arange(K); ok = (i0 < n - K)[..., None].expand_as(idx); Y.index_add_(0, idx[ok], h[ok])
    return dict(Y=Y.reshape(M, n), K=K)


def pic_phased(u, rec, rr=RR, th=TH, use='nearest', up=4, across=False):
    """use='nearest': each direction uses the strip facing it best. 'all': all elements together, as Codex's version does. across=True: th is the angle to the side, for units laid out sideways."""
    Y, K = rec['Y'], rec['K']; M, n = Y.shape; X = torch.fft.fft(Y, dim=1); Z = torch.zeros(M, n * up, dtype=CC); h = n // 2; Z[:, :h] = X[:, :h]; Z[:, -(n - h):] = X[:, h:]; Y = torch.fft.ifft(Z, dim=1) * up; n *= up; fs = u.fs * up; out = np.zeros((len(rr), len(th)), np.float32); R = torch.tensor(rr); A = len(u.arrays); ah = u.ahead.reshape(A, u.n, 3)[:, 0]; flat = torch.view_as_real(Y).reshape(-1, 2)
    for k, t in enumerate(th):
        dr = torch.tensor([math.sin(t), math.cos(t) * math.cos(u.aim), math.cos(t) * math.sin(u.aim)] if across else [0., math.cos(t), math.sin(t)], dtype=D); q = int((ah @ dr).argmax()); e = torch.arange(q * u.n, (q + 1) * u.n) if use == 'nearest' and A > 1 else torch.arange(M); p = R[:, None] * dr; d = (p[:, None] - u.pos[e][None]).norm(dim=2) + (p - u.tx[0][0]).norm(dim=1)[:, None]; x = d / C * fs + K // 2 * up; i = x.floor().long().clamp(0, n - 2); w = (x - i)[..., None].to(torch.float32); v = flat[e[None] * n + i] * (1 - w) + flat[e[None] * n + i + 1] * w; out[:, k] = (torch.view_as_complex(v) * torch.polar(torch.ones_like(d), 2 * pi * u.fc / C * d).to(CC)).sum(1).abs().pow(2).numpy()
    return out / u.n ** 2


def run(u, scheme, P, A, rmax, **k): P, A = torch.as_tensor(P, dtype=D), torch.as_tensor(A, dtype=D); return pic_steered(u, steered(u, P, A, rmax), **k) if scheme == 'steered' else pic_phased(u, phased(u, P, A, rmax), **k)


if __name__ == '__main__':
    import resource; O = {}; peak = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)
    if sys.argv[1] == 'checks':
        u = Unit('lvs34', 67.5); print('turned into the water: middle strip faces', round(math.degrees(math.atan2(u.ahead[200, 2], u.ahead[200, 1])), 1), 'below level')
        # 1. element by element against the textbook formula, far away, on the middle strip
        r = 3000.; a = np.deg2rad(np.arange(15, 60, .05)); f = np.linspace(530e3, 1100e3, 58); dr = torch.tensor(np.stack([0 * a, np.cos(u.aim - a), np.sin(u.aim - a)], 1)); T = taps(u, u.mid[1] + r * dr, f, torch.full((len(a),), r, dtype=D))[:, 1] * r; g = np.maximum(side(T, 1).abs().numpy(), side(T, -1).abs().numpy()); el = np.abs(np.sinc(u.wa[0].item() * f * np.sin(a)[:, None] / C)); w = np.abs(U.lobe(f[None], a[:, None])) * el; k = w > .05; O['element_sum_against_formula'] = dict(worst_difference_in_main_lobe=round(float(np.abs(g - w)[k].max()), 4), correlation=round(float(np.corrcoef(g[k], w[k])[0, 1]), 6)); print(O)
        # 2. one speck, every unit and scheme: where it shows, how wide, and the loudest false copy more than 5 degrees away at the same distance
        rr = np.arange(11.6, 12.4, .005)
        for b, s in (('lvs34', 'steered'), ('lvs34', 'phased'), ('lvs34', 'all'), ('lvs32', 'steered'), ('lvs32', 'phased'), ('ours6', 'phased')):
            ours = b == 'ours6'; aim = 10. if ours else 67.5; u = Unit(b, aim); o = []; th = np.deg2rad(np.arange(-45, 45.01, .1)) if ours else TH
            for dep in ((0., 4., 10.) if ours else (5., 12., 20., 30., 40., 50., 60., 80., 110.)):
                q = math.radians(dep); e = math.radians(aim); p = np.array([[12 * math.sin(q), 12 * math.cos(q) * math.cos(e), 12 * math.cos(q) * math.sin(e)]]) if ours else np.array([[0, 12 * math.cos(q), 12 * math.sin(q)]]); k_ = {} if s == 'steered' else dict(use='all' if s == 'all' else 'nearest', across=ours); I = run(u, 'steered' if s == 'steered' else 'phased', p, np.ones(1), 13., rr=rr, th=th, **k_); i, k = np.unravel_index(I.argmax(), I.shape); v = I.max(0) / I.max(); far = np.abs(np.rad2deg(th) - np.rad2deg(th[k])) > (25 if ours else 5); o.append([dep, round(float(np.rad2deg(th[k])), 1), round(float((v > .5).sum() * .1), 1), round(10 * math.log10(v[far].max() + 1e-12), 1) if far.any() else None])
            O[f'{b} {s}'] = dict(columns=['true angle', 'shown at', 'width deg', 'loudest false copy dB'], rows=o); print(b, s, o, flush=True)
            json.dump(O, open('results/element_checks.json', 'w'), indent=1)
        # 3. the false copy in Codex's picture: one face, speck 45 degrees off it, loudness averaged over 5 single pitches or over many
        th = np.deg2rad(np.linspace(-89, 89, 7121)); G = {}
        for n, f in (('5 single pitches', np.linspace(530e3, 1100e3, 5)), ('400 pitches', np.linspace(530e3, 1100e3, 400))):
            x = U.D * f[None] / C * (np.sin(th)[:, None] - math.sin(math.pi / 4)); z = np.rint(x); g = ((np.sinc(156 * (x - z)) / np.sinc(x - z)) ** 2).mean(1); G[n] = round(10 * math.log10(g[np.abs(th - math.pi / 4) > math.radians(8)].max()), 1)
        O['false copy, speck 45 degrees off one face, dB'] = G; print(G); json.dump(O, open('results/element_checks.json', 'w'), indent=1); print('peak', peak(), 'GB')
    else:
        _, _, b, s, n, aim = sys.argv; n = int(n); P, A = S.lake(n, rmax=44., slope=[.03, .05, .015][n % 3], fish=n >= 100); t = time.time(); u = Unit(b, float(aim)); I = run(u, s, P, A, 46.); f = f'results/el_{b}_{s}_{aim}_{n}.npy'; np.save(f + '.tmp.npy', np.log10(I + 1e-30).astype(np.float16)); os.replace(f + '.tmp.npy', f); print(b, s, n, 'aim', aim, len(P), 'specks', round(time.time() - t), 's, peak', peak(), 'GB', flush=True)
