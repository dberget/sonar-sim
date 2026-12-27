"""What could 468 pieces in a LiveScope-size shell do if arranged differently? Pure beam math, no lakes: how sharp each layout is up-down and left-right, and how strong its ghosts are.
Pieces are Garmin's (0.94 mm along the fan, 4.7 mm across) unless marked 'small' (0.94 mm square, needed to see wide both ways). All fit a 146 x 66 mm face. 530 to 1,100 kHz used as one wide pulse, so a ghost's pieces arrive at different
moments and partly cancel. Ghost = loudest wrong answer anywhere in the 135 x 20 degree view, sender's side fade included. Assumes every piece is heard separately. Usage: python bounds.py"""
import json, math
import torch
torch.set_num_threads(4); C = 1480.; N = 468; P = .146 / 156; F = torch.arange(530e3, 1100.1e3, 7.5e3); WIN = torch.hann_window(len(F) + 2)[1:-1]; NT = 512; rad = math.radians
def line(n, length, turn=0., x=0., y=0.): u = ((torch.arange(n) + .5) / n - .5) * length; return torch.stack([x + u * math.sin(rad(turn)), y + u * math.cos(rad(turn))], 1)
def spiral(n, w, h): k = torch.arange(n) + .5; r, t = (k / n).sqrt(), k * 2.39996323; return torch.stack([r * torch.cos(t) * w / 2, r * torch.sin(t) * h / 2], 1)
def ring(n, w, h): t = torch.linspace(0, 2 * math.pi, 20001); p = torch.stack([torch.cos(t) * w / 2, torch.sin(t) * h / 2], 1); s = torch.cat([torch.zeros(1), (p[1:] - p[:-1]).norm(dim=1).cumsum(0)]); return p[torch.searchsorted(s, (torch.arange(n) + .5) / n * s[-1])]
def uneven(n, length, seed, x=0.): g = torch.Generator().manual_seed(seed); d = .7 + .9 * torch.rand(n, generator=g); u = d.cumsum(0); return torch.stack([torch.full((n,), x), ((u - u[0]) / (u[-1] - u[0]) - .5) * length], 1)
BIG, SM = (.0047, P), (P, P); W, H = .066, .146
LAY = {"Garmin's X (8° turn)": (torch.cat([line(156, H, t) for t in (8, 0, -8)]), BIG), 'Three straight lines': (torch.cat([line(156, H, 0, x) for x in (-.006, 0, .006)]), BIG), 'Three lines, spread wide': (torch.cat([line(156, H, 0, x) for x in (-.030, 0, .030)]), BIG), 'Wide X (25° turn)': (torch.cat([line(156, H, t) for t in (25, 0, -25)]), BIG),
 'Uneven lines, spread wide': (torch.cat([uneven(156, H, s, x) for s, x in ((1, -.030), (2, -.007), (3, .030))]), BIG), 'Oval ring': (ring(N, W - .005, H), BIG), 'Sunflower': (spiral(N, W - .005, H), BIG), 'Cross, small pieces': (torch.cat([line(156, H, 0, -.001), line(156, H, 0, .001), line(156, W, 90)]), SM), 'Sunflower, small pieces': (spiral(N, W, H), SM)}
def view(pos, size, az, el, az0, el0):  # loudness toward (az, el) when aimed at (az0, el0), best moment. Angles from straight out of the face
    d = lambda a, e: torch.stack([torch.sin(a), torch.cos(a) * torch.sin(e)], -1); D, D0 = d(az, el), d(torch.tensor(az0), torch.tensor(el0)); tau = (D - D0) @ pos.T / C; out = torch.zeros(len(D)); ref = None
    for i in range(0, len(D), 4096):
        t = tau[i:i + 4096]; q = torch.polar(torch.ones(1), -2 * math.pi * 7.5e3 * t); z = torch.polar(torch.ones(1), -2 * math.pi * F[0] * t); R = []
        for k in range(len(F)): R.append(z.mean(1)); z = z * q
        f = F[None] / C; pat = lambda D: torch.sinc(size[0] * f * D[:, :1]) * torch.sinc(size[1] * f * D[:, 1:]) * torch.sinc(.0047 * f * D[:, :1]) * torch.sinc(P * f * D[:, 1:])   # piece, then a piece-sized sender
        out[i:i + 4096] = torch.fft.ifft(torch.stack(R, 1) * WIN * pat(D[i:i + 4096]), NT).abs().amax(1) * NT / WIN.sum()
    return out
def width(pos, size, el0, side):  # full width at half loudness, degrees
    a = torch.linspace(0, rad(25), 5001); z = torch.zeros_like(a); p = view(pos, size, a if side else z, z + el0 if side else el0 + a, 0., el0); b = int((p < p[0] * .7071).nonzero()[0]) if (p < p[0] * .7071).any() else 5000; return 2 * math.degrees(a[b].item())
def judge(pos, size):
    r = {}
    for nm, el0 in (('straight', 0.), ('45 off', rad(45))):
        ud, lr = width(pos, size, el0, False), width(pos, size, el0, True); A, E = torch.meshgrid(torch.deg2rad(torch.arange(-12, 12.01, .4)), torch.deg2rad(torch.arange(-67.5, 67.6, .2)), indexing='ij'); A, E = A.reshape(-1), E.reshape(-1); p = view(pos, size, A, E, 0., el0); pk = view(pos, size, torch.zeros(1), torch.tensor([el0]), 0., el0); far = ((E - el0).abs() > rad(1.6 * ud + .3)) | (A.abs() > rad(1.6 * lr + .3)); g = p[far].max() / pk; hz = (p[far] ** 2).mean().sqrt() / pk; r[nm] = dict(updown=ud, leftright=lr, ghost_db=20 * math.log10(g), haze_db=20 * math.log10(hz))
    return r
if __name__ == '__main__':
    O = {}
    print(f"{'':28s} straight ahead: up-down | left-right | ghost | haze      45 deg off: up-down | left-right | ghost | haze")
    for k, (p, s) in LAY.items():
        p = p.float(); assert len(p) == N and p[:, 0].abs().max() <= W / 2 + 1e-4 and p[:, 1].abs().max() <= H / 2 + 1e-4, k; r = judge(p, s); O[k] = r; f = lambda q: f"{q['updown']:5.2f} | {q['leftright']:5.1f} | {q['ghost_db']:5.0f} dB | {q['haze_db']:4.0f} dB"; print(f"{k:28s} {f(r['straight'])}      {f(r['45 off'])}", flush=True)
    json.dump(O, open('results/results_bounds.json', 'w'), indent=1)
