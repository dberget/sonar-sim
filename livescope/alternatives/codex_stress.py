"""Codex's own close-echo fits (its three-strip X with coherent468.Fit, and its sunflower with sunfit468.SunFit), on its own cached lakes, under things the fit is not told. Reads ../../arrays only.
plain = its test as published (pair 14 inches apart at 100 ft, second fish 0-3 dB weaker, up to 1 degree aside). speed = water 1% faster than the fit believes (distance kept right, so only angles suffer). pieces = 0.5 dB and 5 degrees of error per piece. three = a third fish 1.6 to 2.4 gaps away.
Usage: SONAR_FORWARD=1 python codex_stress.py <repeats per heading>"""
import json, math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(H, '..', '..', 'arrays'))
import numpy as np
import ping468 as p
from coherent468 import Fit, acquire, selector
from joint_holdout import HOLD
from live468 import INDEX
from sunfit468 import SunFit
from sunflower468 import cache, geometry
from test_elements468 import target
from transmit468 import SIGMA, weight


def echo(r, el, az, phase, t, arr, c):
    row = p.sources(target(r, el, az), p.RPM)[0]; lr = np.linalg.norm(row[:3] - arr, axis=1); tau = 2 * r / p.C + (lr - r) / c; return ((row[4] + 1j * row[5]) * r / lr * np.exp(1j * (phase - 2 * np.pi * p.F * tau)))[:, None] * np.exp(-.5 * ((t - tau[:, None]) / p.SIG) ** 2)


ids = np.flatnonzero((p.RANGES >= 28) & (p.RANGES < 31)); t = INDEX[ids] / p.FS; rs = p.RANGES[ids]; g = 8192 * (t * p.C / 20) ** 2; O = {}
for unit in ('X', '180x32'):
    arr = p.ARR if unit == 'X' else geometry(unit); folder = HOLD if unit == 'X' else cache(unit, 92761)
    if unit == 'X': fit, mat = Fit(rs.mean()), selector(rs.mean()); read = lambda x: [(i, *fit.estimate(x[:, i])) for i in acquire(x, rs, mat)]
    else: sun = SunFit(rs, arr); read = lambda x: list(sun.run(x))
    for mode in ('plain', 'speed', 'pieces', 'three'):
        c = p.C * (1.01 if mode == 'speed' else 1.); rng = np.random.default_rng(424242); cal = np.random.default_rng(99); a, b = (.5, 5.) if mode == 'pieces' else (.1, .8); gain = 10 ** (cal.normal(0, a, 468) / 20) * np.exp(1j * np.radians(cal.normal(0, b, 468))); R = {k: [0, 0, 0] for k in (-45, -55)}
        for n in p.STEPS:
            lake = np.load(folder / f'lake{n}.npy', mmap_mode='r')[:, INDEX[ids]]
            for _ in range(int(sys.argv[1])):
                az, el, r, ratio, d3 = rng.uniform(-6, 6), rng.uniform(4, 8), rng.uniform(28.5, 30.8), 10 ** (-rng.uniform(0, 3) / 20), rng.uniform(1.6, 2.4) * rng.choice([-1, 1]); ph = rng.uniform(0, 2 * np.pi, 3); side = rng.uniform(-1, 1, 2); off = np.degrees(p.D / (2 * r)); sig = echo(r, el - off, az, ph[0], t, arr, c) + ratio * echo(r, el + off, az + side[0], ph[1], t, arr, c)
                if mode == 'three': sig = sig + .8 * echo(r, el + 2 * off * d3, az + side[1], ph[2], t, arr, c)
                noise = rng.normal(size=lake.shape) + 1j * rng.normal(size=lake.shape)
                for ts in R:
                    x = ((lake + weight(ts) * sig) * gain[:, None] + SIGMA * noise) * g; x = ((np.rint(x.real).clip(-2048, 2047) + 1j * np.rint(x.imag).clip(-2048, 2047)) / g).astype('F'); ok = wide = False
                    for i, q, s in read(x):
                        if abs(rs[i] - r) < .1 and s >= 3: sep = math.radians(q[1] - q[0]) * rs[i]; space = abs(sep - p.D) < .07; ok |= space and abs(q.mean() - el) < .45; wide |= space
                    R[ts][0] += ok; R[ts][1] += wide; R[ts][2] += 1
        O[f'{unit} {mode}'] = {str(k): dict(right_pct=round(100 * v[0] / v[2], 1), spacing_right_pct=round(100 * v[1] / v[2], 1), trials=v[2]) for k, v in R.items()}; json.dump(O, open(os.path.join(H, 'results/codex_stress.json'), 'w'), indent=1); print(unit, mode, O[f'{unit} {mode}'], flush=True)
