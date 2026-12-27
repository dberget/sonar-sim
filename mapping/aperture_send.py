"""What changing the sending aperture buys on one LiveScope strip (146 mm, 156 pieces, 800 kHz), aimed 30 degrees off its face, at 40 ft. Listening always uses the whole strip, focused in software after the ping.
Same watts however many pieces send. Covers = angle lit to half strength. Spot = how finely two fish can be told apart up and down. Ghost = loudest wrong answer inside the 135 degree view. Usage: python aperture_send.py"""
import math, numpy as np
C, N, L, f, R = 1480., 156, .146, 800e3, 12.2; d = L / N; x = (np.arange(N) - (N - 1) / 2) * d; a0 = math.radians(30); a = np.radians(np.arange(-67.5, 67.5, .01)); dist = lambda a, u: np.sqrt(R * R + u * u - 2 * R * u * np.sin(a)[:, None]); el = np.sinc(d * f / C * np.sin(a))
def beam(n, aim=a0): u = x[(N - n) // 2:(N - n) // 2 + n]; w = np.hanning(n + 2)[1:-1] if n > 3 else np.ones(n); p = np.abs((np.exp(2j * np.pi * f / C * (dist(np.array([aim]), u) - dist(a, u))) * w).sum(1)) / w.sum(); return p * el, w.sum() / math.sqrt((w ** 2).sum())
def width(p, k, h=.7071): i = j = k; t = p[k] * h; return (lambda i, j: (a[j] - a[i]))(*[next((q for q in r if p[q] < t), r[-1]) for r in (range(k, -1, -1), range(k, len(a)))])
rx, _ = beam(N); k = int(np.argmin(abs(a - a0))); e0 = beam(1)[0][k]
print('pieces sending | covers | spot at 40 ft | worst ghost | louder at the fish')
for n in (1, 4, 10, 20, 39, 78, 156):
    tx, g = beam(n); p = tx * rx; w = width(p, k); far = abs(a - a0) > 2.2 * w; print(f'{n:14d} | {min(math.degrees(width(tx, k)), 135):5.1f} deg | {w * R / .0254:5.1f} in | {20 * math.log10(p[far].max() / p[k]):5.0f} dB | {20 * math.log10(g * tx[k] / e0):+5.1f} dB')
print(f'echo time to 50 ft: {2 * 15.24 / C * 1e3:.0f} ms, so about {1 / (2 * 15.24 / C) / 15:.1f} pings fit in each picture at 15 pictures a second')
