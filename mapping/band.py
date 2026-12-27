"""Measures how fast the flat lake bottom fattens with distance on a live sonar screen. A flat bottom is thin, so the fattening is the sonar's own blur: width^2 = floor^2 + (range x beam angle)^2.
Brightness is the on-screen color level, not true loudness, so this gives a fair comparison between units on one screen and a rough beam angle, not an exact one. Usage: python band.py <frame1.png> <frame2.png>"""
import sys, math, numpy as np
from PIL import Image
# pixel of 0 ft and pixels per ft across; (pixel, ft) pairs down; rows to use
CFG = [(0, 'LVS34', (131, 12.57), (110, 5, 17.2), (205, 372), (20, 66)), (0, 'LVS44', (134, 12.57), (474, 5, 19.4), (590, 724), (20, 66)), (1, 'LVS34', (121, 8.465), (89, 5, 12.75), (180, 372), (25, 130)), (1, 'LVS44', (121, 8.465), (453, 5, 15.0), (575, 724), (25, 130))]
im = [np.asarray(Image.open(p).convert('RGB')).astype(float).sum(2) for p in sys.argv[1:3]]; OUT = {}
for k, name, (x0, px), (yr, dr, py), (a, b), (r0, r1) in CFG:
    I = im[k]; R, W = [], []
    for r in np.arange(r0, r1, 4.):
        c = I[a:b, int(x0 + (r - 1.6) * px):int(x0 + (r + 1.6) * px)]; g = [j for j in range(c.shape[1]) if c[:, j].min() < 250 or True]; p = np.median(c[:, g], 1); p = np.convolve(np.pad(p, 2, 'edge'), np.ones(5) / 5, 'valid'); bg = np.percentile(p, 8); top = p.max(); i = int(p.argmax()); h = bg + .5 * (top - bg); u = i
        while u > 0 and p[u] > h: u -= 1
        d = i
        while d < len(p) - 1 and p[d] > h: d += 1
        if u > 0 and d < len(p) - 1: R.append(r); W.append((d - u) / py)
    R, W = np.array(R), np.array(W); A = np.stack([np.ones_like(R), R ** 2], 1); w = np.ones_like(R); 
    for _ in range(20): s = np.linalg.lstsq(A * w[:, None], W ** 2 * w, rcond=None)[0]; e = np.abs(W ** 2 - A @ s); w = 1 / np.sqrt(1 + (e / (np.median(e) + 1e-6)) ** 2)
    th = math.degrees(math.sqrt(max(s[1], 1e-9))); OUT[k, name] = th; print(f'frame {k + 1} {name}: band', ' '.join(f'{r:.0f}ft:{v:.1f}' for r, v in zip(R, W)), f'| beam about {th:.2f} degrees')
for f in (530e3, 700e3, 900e3, 1100e3): print(f'{f / 1e3:5.0f} kHz:', ', '.join(f'{n} {np.mean([v for (k, m), v in OUT.items() if m == n]):.2f} deg -> face {.88 * 1480 / f / math.radians(np.mean([v for (k, m), v in OUT.items() if m == n])) * 1e3:.0f} mm one-way, {.64 * 1480 / f / math.radians(np.mean([v for (k, m), v in OUT.items() if m == n])) * 1e3:.0f} mm two-way' for n in ('LVS34', 'LVS44')))
