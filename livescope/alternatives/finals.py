"""Echo tests for the finalists: real echoes from mud and fish, summed piece by piece, then read two ways. Rules are in SCORING.md.
simple = one picture method for all (compare the lines with what a speck would give). fit = Codex-style: find the pair of specks that best explains the lines; separations are never supplied.
The fit is told nothing about wrong sound speed, piece errors or extra fish in the stress runs. Usage: python finals.py <design json> <set> <first scene> <scenes>   (set: far or near)"""
import json, math, os, sys, time
import numpy as np
import torch
import core as K

C, pi = K.C, math.pi; AIM = float(os.environ.get('AIM', 67.5)); TAG = '' if AIM == 67.5 else f'@aim{AIM:g}'; rad = math.radians
SET = dict(far=dict(r=30.48, sep=.3556, dep=(3., 9.)), near=dict(r=10.06, sep=.1778, dep=(8., 25.))); NF = 115; CHUNK = 200; GATE = C / (4 * (K.F1 - K.F0) / (NF - 1))   # with this pitch spacing, distances repeat every 2 x GATE, so mud is laid over exactly that much


def load(path):
    o = json.load(open(path)); t = o['pieces']; p = [[a['x'], a['y'], a['z'], a['facing_tilt_deg'], a['facing_side_deg'], a['width'], a['height']] for a in t]; w = None
    if 'line' in t[0]: l = np.array([a['line'] for a in t]); h = np.array([a['phase_deg'] // 90 for a in t]); w = (l, h, l // 4)
    d = K.Design(o['name'], p, o['use'], w); return K.mixed(d, np.array([a['listen_line'] for a in t]), o['sends_wide'], o['name']) if 'listen_line' in t[0] else d


def place(dep, side, r): return r * K.look(torch.tensor(np.radians(AIM - np.atleast_1d(dep))), torch.tensor(np.radians(np.atleast_1d(side) * np.ones(len(np.atleast_1d(dep))))))   # degrees below level -> along the fan


def mud(g, r, half, depth):             # specks of a rough mud bottom whose distance is within the stretch being looked at; same loudness rule as the lakes
    n = 60000; R = np.exp(g.uniform(math.log(max(1., (max(r - half - 1., depth * .3)))), math.log(r + half + 1.), n)); keep = np.ones(n, bool); y = np.sqrt(np.maximum(R ** 2 - depth ** 2, .01)) * np.where(g.uniform(size=n) < .12, -1, 1); x = g.uniform(-.45, .45, n) * R; z = depth + g.normal(0, .01, n); d = np.sqrt(x * x + y * y + z * z); k = np.abs(d - r) < half; area = .9 * R * R * math.log((r + half + 1.) / max(1., max(r - half - 1., depth * .3))) / n; a = g.normal(0, 1, n) * np.sqrt(area) * np.clip(depth / d, .01, 1) * .05
    A = rad(AIM); return torch.tensor(np.stack([x, y * math.sin(A) - z * math.cos(A), y * math.cos(A) + z * math.sin(A)], 1)[k]), a[k]   # water frame -> unit frame (fan's middle is +z)


class Reader:                           # the table of what every spot would sound like is worked out slice by slice and never kept: it would be 3 GB for the sharpest designs
    def __init__(self, d, st):
        self.d, self.st = d, st; s = SET[st]; self.f = K.band(NF); self.m = K.Model(d, self.f); self.k = torch.tensor(4 * pi * self.f / C, dtype=self.m.ft, device=self.m.dv); self.r = s['r']; b = json.load(open('results/reference.json'))[st]; self.noise = b; self.ab = torch.exp(-2 * self.r * .22e-6 * (torch.tensor(self.f, dtype=self.m.ft, device=self.m.dv) / 1e3) ** 2 / 8.686)   # water soaks up high pitches; noise per line per pitch, same for every design
        j = K.judge(d, 39 if d.line is None else 77, psis=(AIM - np.mean(s['dep']),), rngs=(s['r'],)); self.ud, self.lr = j['updown'], min(j['leftright'], 20.); self.dep = np.arange(s['dep'][0] - 2.5, s['dep'][1] + 2.5, self.ud / 7); self.side = np.arange(-8, 8.01, max(.25, self.lr / 5)) if self.lr < 15 else np.array([0.]); D, S = np.meshgrid(self.dep, self.side, indexing='ij'); self.D, self.S = D.ravel(), S.ravel(); self.n2 = torch.cat([self.models(self.D[i:i + CHUNK], self.S[i:i + CHUNK]).norm(dim=(1, 2)) for i in range(0, len(self.D), CHUNK)]); self.shape = self.models(self.D[:1], self.S[:1]).shape[1:]; self.lag = np.arange(-.045, .0451, .003); self.rot = torch.polar(torch.ones(len(self.lag), NF, device=self.m.dv, dtype=self.m.ft), torch.tensor(self.lag, dtype=self.m.ft, device=self.m.dv)[:, None] * self.k[None])

    def models(self, dep, side, c=C, err=None): return torch.cat([self.m.lines(place(dep[i:i + 400], side[i:i + 400], self.r), c, err) * self.ab for i in range(0, len(dep), 400)])

    def bottom(self, g, depth, c=C, err=None):
        Y = torch.zeros(self.shape, dtype=torch.complex64 if self.m.ft == torch.float32 else torch.complex128, device=self.m.dv); P, a = mud(g, self.r, GATE, depth)
        for i in range(0, len(P), 400): q = P[i:i + 400]; dr = (q.norm(dim=1) - self.r).to(self.m.ft).to(self.m.dv) * (C / c); A = torch.tensor(a[i:i + 400], dtype=self.m.ft, device=self.m.dv); w = torch.polar(A[:, None].abs() * torch.ones_like(self.k)[None], -dr[:, None] * self.k[None] + pi * (A[:, None] < 0)); Y += torch.einsum('plf,pf->lf', self.m.lines(q, c, err), w)
        return Y * self.ab

    def record(self, base, g, fish, c=C, err=None):                      # fish: (dep, side, dr, strength, phase), over the mud already recorded
        Y = base.clone()
        for dep, side, dr, s, ph in fish: Y += self.m.lines(place(dep, side, self.r), c, err)[0] * self.ab * s * torch.polar(torch.ones_like(self.k), -dr * self.k + ph)[None]
        n = torch.tensor(g.normal(size=(2, *Y.shape)), dtype=self.m.ft, device=self.m.dv) * self.noise / math.sqrt(2); return Y + torch.complex(n[0], n[1])

    def simple(self, Ys):               # loudness on depth x side x distance, for a stack of recordings at once
        o = [[] for _ in Ys]; Z = torch.stack(Ys)
        for i in range(0, len(self.D), CHUNK):
            z = torch.einsum('glf,ylf->ygf', self.models(self.D[i:i + CHUNK], self.S[i:i + CHUNK]).conj(), Z); v = ((z @ self.rot.T).abs() / self.n2[i:i + CHUNK][None, :, None]).cpu().numpy()
            for q, w in zip(o, v): q.append(w)
        return [np.concatenate(q).reshape(len(self.dep), len(self.side), -1) for q in o]

    def allowed(self, gap): w = math.degrees(SET[self.st]['sep'] / self.r); return (gap >= .5 * w) & (gap <= 2 * w)     # pairs half to twice the tested spacing, same for every design and both methods

    def pair_simple(self, I):           # at the loudest spot's distance: two peaks with a dip between them along up-down
        i, j, l = np.unravel_index(I.argmax(), I.shape); v = I[:, max(0, j - 1):j + 2, max(0, l - 1):l + 2].max((1, 2)); pk = [k for k in range(1, len(v) - 1) if v[k] >= v[k - 1] and v[k] > v[k + 1]]; best = None
        for k in pk:
            if k == i or not self.allowed(abs(self.dep[i] - self.dep[k])): continue
            a, b = sorted((i, k)); dip = 20 * math.log10(v[k] / v[a:b + 1].min())
            if dip >= 3 and v[k] > v[i] * 10 ** -.5 and (best is None or v[k] > best[3]): best = (self.dep[a], self.dep[b], dip, float(v[k]))
        return best, (self.dep[i], self.side[j], float(I.max()), l)

    def pair_fit(self, Y, at):          # the two specks that together explain the lines best, near the loudest spot; score = how much less is left over than with one speck
        y = Y * self.rot[at[3]][None]; nd, ns = len(self.dep), len(self.side); i0, j0 = int(np.abs(self.dep - at[0]).argmin()), int(np.abs(self.side - at[1]).argmin()); reach = int(2 * math.degrees(SET[self.st]['sep'] / self.r) / (self.dep[1] - self.dep[0])) + 1; I = np.arange(max(0, i0 - reach), min(nd, i0 + reach + 1)); J = np.arange(max(0, j0 - 4), min(ns, j0 + 5)); g = (I[:, None] * ns + J).ravel(); W = (self.models(self.D[g], self.S[g]) / self.n2[torch.tensor(g, device=self.n2.device)][:, None, None]).reshape(len(g), -1); H = (W.conj() @ W.T).cpu().numpy().astype(complex); q = (W.conj() @ y.reshape(-1)).cpu().numpy().astype(complex)
        d = np.repeat(self.dep[I], len(J)); e = np.abs(q) ** 2; c2 = np.minimum(np.abs(H) ** 2, .9999); pair = (e[:, None] + e[None] - 2 * (q.conj()[:, None] * H * q[None]).real) / (1 - c2); pair[~self.allowed(np.abs(d[:, None] - d[None]))] = -1; a, b = np.unravel_index(pair.argmax(), pair.shape); one = int(e.argmax()); A, B = np.linalg.solve(np.array([[1, H[a, b]], [H[b, a], 1]]) + 1e-6 * np.eye(2), q[[a, b]]); left1, left2 = np.abs(q - H[:, one] * q[one]).max(), np.abs(q - H[:, a] * A - H[:, b] * B).max(); weak = 20 * math.log10(min(abs(A), abs(B)) / max(abs(A), abs(B)) + 1e-9); return sorted((d[a], d[b])), 20 * math.log10(left1 / left2), weak, float(np.sqrt(left1))


def scene(g, st):
    s = SET[st]; dep = g.uniform(*s['dep']); gap = math.degrees(s['sep'] / s['r']); return dict(dep=dep, gap=gap, side=g.uniform(-6, 6), off=g.uniform(-1, 1), weak=10 ** (-g.uniform(0, 3) / 20), ph=g.uniform(0, 2 * pi, 3), depth=g.uniform(6, 9), third=(g.uniform(1.6, 2.4) * g.choice([-1, 1]), g.uniform(-1, 1)), err=g.normal(size=(2, K.N)))


def run(path, st, first, count):
    d = load(path); R = Reader(d, st); name = os.path.basename(path)[:-5]; F = f'results/finals_{name}{TAG}_{st}.jsonl'; done = {json.loads(l)['scene'] for l in open(F)} if os.path.exists(F) else set(); t0 = time.time()
    for n in range(first, first + count):
        if n in done: continue
        q = scene(np.random.default_rng(n), st); o = dict(scene=n, truth=[q['dep'] - q['gap'] / 2, q['dep'] + q['gap'] / 2], side=q['side'])
        er = torch.polar(torch.tensor(10 ** (q['err'][0] * .5 / 20), dtype=R.m.ft, device=R.m.dv), torch.tensor(np.radians(q['err'][1] * 5.), dtype=R.m.ft, device=R.m.dv)); kw = dict(plain={}, speed=dict(c=C * 1.01), pieces=dict(err=er)); base = {k: R.bottom(np.random.default_rng((n, 7)), q['depth'], **v) for k, v in kw.items()}
        jobs = []
        for ts in (-45, -55):
            s = 10 ** (ts / 20); two = [(q['dep'] - q['gap'] / 2, q['side'], 0., s, q['ph'][0]), (q['dep'] + q['gap'] / 2, q['side'] + q['off'], 0., s * q['weak'], q['ph'][1])]; third = [(q['dep'] + q['third'][0] * q['gap'], q['side'] + q['third'][1], 0., s * .8, q['ph'][2])]
            for k, (nm, fish, how) in enumerate((('none', [], 'plain'), ('one', two[:1], 'plain'), ('plain', two, 'plain'), ('speed', two, 'speed'), ('pieces', two, 'pieces'), ('three', two + third, 'plain'))):
                if nm == 'none' and ts == -55: continue
                jobs.append((f'{nm}{ts}', R.record(base[how], np.random.default_rng((n, 11, k, -ts)), fish, **kw[how])))
        for (nm, Y), I in zip(jobs, R.simple([Y for _, Y in jobs])): a, at = R.pair_simple(I); b = R.pair_fit(Y, at); o[nm] = dict(simple=None if a is None else [round(float(v), 3) for v in a[:3]] + [float(f'{a[3]:.4g}')], peak=[round(float(v), 3) for v in at[:2]] + [float(f'{at[2]:.4g}')], fit=[round(float(b[0][0]), 3), round(float(b[0][1]), 3), round(b[1], 2), round(b[2], 2)], median=float(f'{np.median(I):.4g}'))
        open(F, 'a').write(json.dumps(o) + '\n')
    print(name, st, count, 'scenes', round(time.time() - t0), 's; own widths', round(R.ud, 2), round(R.lr, 2), flush=True)


def reference():                        # noise: a -45 dB fish 100 ft out, 6 degrees below level, stands 40 dB above it on the LVS34 as wired
    d = K.lvs34(); f = K.band(NF); m = K.Model(d, f); w = float((m.lines(place(6., 0., 30.48)) * torch.exp(-2 * 30.48 * .22e-6 * (torch.tensor(f, dtype=m.ft, device=m.dv) / 1e3) ** 2 / 8.686)).norm()); far = w * 10 ** (-45 / 20) / 100; json.dump(dict(far=far, near=far * (10.06 / 30.48) ** 2), open('results/reference.json', 'w'))


if __name__ == '__main__': reference() if sys.argv[1] == 'reference' else run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
