"""Does the existing echo maker (../mapping/focus.py, field) agree with the exact element-by-element sum used here? Same sender, same points, receivers at LVS34 element positions.
The exact sum is written out again from the formulas, at exact path lengths, with no rounding of arrival times. Reads ../mapping, changes nothing there."""
import json, math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'mapping')); sys.dont_write_bytecode = True
import torch, focus as Fo, quiet as Q, mud
from hdr import D, pi, TA, DF, c
g = torch.Generator().manual_seed(1); n = 300; P = torch.stack([(torch.rand(n, generator=g, dtype=D) - .5) * 2, 8 + 6 * torch.rand(n, generator=g, dtype=D), 1 + 2.5 * torch.rand(n, generator=g, dtype=D)], 1); A = torch.randn(n, generator=g, dtype=D)
e = (torch.arange(0, 156, 14, dtype=D) - 77.5) * .146 / 156; tx = torch.tensor([0., 0., .57], dtype=D); rx = torch.stack([0 * e, -e * math.sin(TA), .57 + e * math.cos(TA)], 1); T0 = 2 * 7.5 / c; O = {}
out = Fo.field([(P, A, False)], None, None, tx, rx, T0)
for j, f in enumerate(Q.F3):
    k = torch.arange(Q.K0[j] - Q.HB, Q.K0[j] + Q.HB, dtype=D) * DF; Y = []
    for m in range(len(rx)):
        y = 0.
        for tu in (0, 1):
            for ru in (0, 1):
                a = torch.tensor([1., 1., 1 - 2. * tu], dtype=D); b = torch.tensor([1., 1., 1 - 2. * ru], dtype=D); L1 = (P * a - tx).norm(dim=1); L2 = (P * b - rx[m]).norm(dim=1); E1, E2 = torch.atan2((P * a)[:, 2] - tx[2], P[:, 1]), torch.atan2((P * b)[:, 2] - rx[m, 2], P[:, 1]); z1, z2 = torch.sin(torch.atan2(P[:, 0] - tx[0], P[:, 1])), torch.sin(torch.atan2(P[:, 0] - rx[m, 0], P[:, 1]))
                w = A * (-.98) ** (tu + ru) * torch.sinc(.135 * f / c * z1) * torch.sinc(.045 * f / c * z2) * torch.sinc(1.6e-3 * f / c * torch.sin(E1 - TA)) * torch.sinc(1.4e-3 * f / c * torch.sin(E2 - TA)) * mud.visor(-E1, .02 * f / 450e3) * mud.visor(-E2, .02 * f / 450e3) * 10 ** (-.22e-6 * (f / 1e3) ** 2 * (L1 + L2) / 20) / L1 / L2; y = y + (w[None] * torch.exp(-2j * pi * k[:, None] * ((L1 + L2) / c - T0)[None])).sum(1)
        Y.append(y * (Q.SP[f].abs() ** 2)[Q.K0[j] - Q.HB:Q.K0[j] + Q.HB] * Q.WIN)
    Y = torch.stack(Y); X = out[:, j]; r = (X.conj() * Y).sum() / (X.abs().pow(2).sum() * Y.abs().pow(2).sum()).sqrt(); O[f'{f / 1e3:.0f} kHz'] = dict(agreement=round(r.abs().item(), 4), leftover_dB=round(10 * math.log10(((X - Y).abs().pow(2).sum() / Y.abs().pow(2).sum()).item()), 1))
json.dump(O, open(os.path.join(H, 'results/crosscheck.json'), 'w'), indent=1); print(O)
