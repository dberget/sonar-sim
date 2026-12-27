"""Gemini's bet: does focusing up close sharpen a LiveScope strip? One 146 mm strip of 156 pieces, aimed 30 degrees off by pitch (790 kHz) or 22 degrees (1,055 kHz). The strip is cut into sections; each section keeps the fixed
quarter-wave wiring and gets one adjustable delay. 1 section = wiring as we think it is. 156 = every piece adjustable. Sending and listening both use the strip. No mud, no noise. Usage: python nearfocus.py"""
import numpy as np
C, N, L = 1480., 156, .146; d = L / N; x = (np.arange(N) - (N - 1) / 2) * d; FT = .3048
def spot(R, f, K, focus_send):
    s0 = C / (4 * f * d); th = np.arcsin(s0); a = th + np.radians(np.arange(-12, 12, .004)); dist = lambda a, u: np.sqrt(R * R + u * u - 2 * R * u * np.sin(a)[:, None]); want = R - dist(np.array([th]), x)[0]; ramp = x * s0; sec = np.arange(N) * K // N
    fix = ramp + np.array([np.mean((want - ramp)[sec == sec[i]]) for i in range(N)]) if K > 1 else ramp; H = lambda w: np.abs(np.exp(2j * np.pi * f / C * (R - dist(a, x) - w)).mean(1)); p = H(fix) * (H(fix) if focus_send else H(ramp)); k = p.argmax(); h = p[k] * .7071; i = j = k
    while i > 0 and p[i] > h: i -= 1
    while j < len(p) - 1 and p[j] > h: j += 1
    m = p.copy(); w = max(j - i, 1); m[max(0, k - int(1.6 * w)):k + int(1.6 * w)] = 0; return (a[j] - a[i]) * R / .0254, 20 * np.log10(m.max() / p[k]), 20 * np.log10(p[k])
print('Spot size in inches (worst ghost dB, loudness dB against a perfectly focused strip), both ways focused')
for f in (790e3, 1055e3):
    for Rft in (10, 15, 20, 33, 50, 100): print(f'{f / 1e3:5.0f} kHz {Rft:4d} ft | ' + ' | '.join(f'{K} section{"s" * (K > 1)}: {w:4.1f} in ({g:3.0f}, {l:5.1f})' for K in (1, 4, 6, 12, 156) for w, g, l in [spot(Rft * FT, f, K, True)]) + f' | listen only, 6: {spot(Rft * FT, f, 6, False)[0]:4.1f} in')
