import numpy as np; c = 1480.; f = 600e3; x = np.linspace(-3, 3, 12001)
def rx(R, w, shade, sq=0.):
    e = np.r_[0, np.cumsum(w)] / 100; e -= e[-1] / 2; out = 0
    for i in range(len(w)):
        p = np.linspace(e[i], e[i + 1], 120); ctr = (e[i] + e[i + 1]) / 2; out = out + shade[i] * np.exp(2j * np.pi * f / c * (np.sqrt((x[:, None] - p) ** 2 + R * R) - np.hypot(ctr - sq, R))).sum(1)
    return np.abs(out)
def tx(R, T, sq=0.): p = np.linspace(-T / 2, T / 2, 400); return np.abs(np.exp(2j * np.pi * f / c * (np.sqrt((x[:, None] - p) ** 2 + R * R) - p * -sq / R * 1.)).sum(1))
def rep(p): i = p.argmax(); h = p[i] / 2 ** .5; a = b = i
def meas(p):
    i = p.argmax(); h = p[i] / 2 ** .5; a = b = i
    while p[a] > h: a -= 1
    while p[b] > h: b += 1
    l, r = a, b
    while l > 0 and p[l - 1] < p[l]: l -= 1
    while r < len(p) - 1 and p[r + 1] < p[r]: r += 1
    return (x[b] - x[a]) * 100, 20 * np.log10(max(p[:l + 1].max(), p[r:].max()) / p[i])
U, A = [5.] * 8, [3.2, 4.1, 5.2, 6.5, 6.5, 5.2, 4.1, 3.2]; hn = lambda n: np.hanning(n + 2)[1:-1]
print('\nside-scan bar at 25 m, 600 kHz: blur cm, worst ghost dB'); 
for nm, w, s, T in (('as tested: equal parts, wide send beam', U, np.ones(8), .05), ('uneven parts', A, np.ones(8), .05), ('uneven parts + shading', A, hn(8), .05), ('equal parts + shading', U, hn(8), .05), ('equal parts + shading, 20 cm send bar', U, hn(8), .20)):
    print(f'{nm:42s} straight ahead %5.1f %5.0f' % meas(rx(25, w, s) * tx(25, T)), '   aimed 1 deg off %5.1f %5.0f' % meas(rx(25, w, s, .436) * tx(25, T, .436 if T > .1 else 0)))
