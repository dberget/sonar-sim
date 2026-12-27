"""Along-track sharpness of a side-scan bar, from exact path lengths. Blur = -3 dB width of the two-way response to a point."""
import numpy as np
c = 1480.
def field(x, R, pts, f, w=None, foc=None):  # one-way response at (x, R) from points on the bar; foc = range the delays are set for, held constant over each segment
    d = np.sqrt((x[:, None] - pts[None]) ** 2 + R * R); ph = d
    if foc is not None: ph = d - foc[None]
    return (np.exp(2j * np.pi * f / c * ph) / len(pts)).sum(1)
def bar(L, n=1200): return (np.arange(n) + .5) / n * L - L / 2
def seg_delay(pts, L, M, R):  # ideal focus delay sampled at each segment centre
    k = np.clip(((pts + L / 2) / L * M).astype(int), 0, M - 1); ctr = (k + .5) * L / M - L / 2; return np.sqrt(ctr ** 2 + R * R)
def width(x, p):
    i = p.argmax(); h = p[i] / np.sqrt(2); a = i; b = i
    while a > 0 and p[a] > h: a -= 1
    while b < len(p) - 1 and p[b] > h: b += 1
    main = np.abs(x - x[i]) < 1.5 * (x[b] - x[a]); return (x[b] - x[a]) * 100, 20 * np.log10(p[~main].max() / p[i])
D = {'ordinary bar 1 MHz, 20 cm': (1e6, .20, None, None), 'ordinary bar 455 kHz, 20 cm': (455e3, .20, None, None),
     'self-focusing 500 kHz, 30 cm, 6 parts': (500e3, .30, 6, .05), 'self-focusing 600 kHz, 40 cm, 8 parts': (600e3, .40, 8, .05), 'self-focusing 1 MHz, 30 cm, 8 parts': (1e6, .30, 8, .0375), 'same 600 kHz 40 cm bar, no focusing': (600e3, .40, 'flat', .05)}
Rs = (3, 5, 10, 15, 25, 40); loss = {1e6: .25, 600e3: .09, 500e3: .065, 455e3: .055}  # fresh water absorption about 0.25 f^2 dB/m at f in MHz
print('blur in cm (and worst ghost level, dB)'); print(f"{'design':40s}" + ''.join(f'{r:>14d} m' for r in Rs))
for k, (f, L, M, T) in D.items():
    o = []
    for R in Rs:
        x = np.linspace(-1.5, 1.5, 6001); p = bar(L)
        if M is None: a = np.abs(field(x, R, p, f)) ** 2
        else: a = np.abs(field(x, R, bar(T, 200), f)) * np.abs(field(x, R, p, f, foc=None if M == 'flat' else seg_delay(p, L, M, R)))
        w, g = width(x, a); o.append(f'{w:7.1f} ({g:4.0f})')
    print(f'{k:40s}' + ''.join(f'{v:>16s}' for v in o))
print('\ntop speed with no gaps between pings (mph): blur width x beams per ping / time for sound to return'); print(f"{'design':40s}" + ''.join(f'{r:>14d} m' for r in Rs[2:]))
for k, (f, L, M, T) in D.items():
    if M == 'flat': continue
    n = 3 if M else 1; o = []
    for Rm in Rs[2:]:  # worst place is close in, where the beam is narrowest: judge at 5 m
        x = np.linspace(-1.5, 1.5, 6001); p = bar(L); a = np.abs(field(x, 5, p, f)) ** 2 if M is None else np.abs(field(x, 5, bar(T, 200), f)) * np.abs(field(x, 5, p, f, foc=seg_delay(p, L, M, 5))); o.append(width(x, a)[0] / 100 * n / (2 * Rm / c) * 2.237)
    print(f'{k:40s}' + ''.join(f'{v:16.1f}' for v in o))
