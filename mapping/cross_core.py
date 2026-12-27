"""ChatGPT's receiver layouts and mine, same lakes, same surface bounce. Every layout uses full time-delay beams; mine also gets its adaptive method."""
import json, math, sys, time, torch, lake3d as L3, hard
D, Cx, NR, FS = torch.float64, torch.complex128, L3.NR, L3.FS; c, F0, LAM = L3.c, L3.F0, L3.LAM; CG = json.load(open('cg_layouts.json')); f = torch.fft.fftfreq(NR, 1 / FS, dtype=D)
def beams(z, how):
    if how[1] == 'mvdr':
        M = L3.M; el = L3.ELS; S = torch.exp(2j * math.pi / LAM * L3.STAVE[:, None] * torch.sin(el)[None]); R = L3.sm(z[:, None] * z[None].conj()).permute(2, 0, 1); tr = R.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        P = 1 / torch.einsum('ma,tmn,na->ta', S.conj(), torch.linalg.inv(R + (.05 * tr + 1e-30)[:, None, None] * torch.eye(M, dtype=D)), S).real.clamp(min=1e-30); u = torch.sin(el); ok = el > math.radians(2); P = P[:, ok]; th = el[ok]; k = P.argmax(-1).clamp(1, len(th) - 2); a, b, d = (torch.log(P.gather(-1, (k + j)[:, None])[:, 0]) for j in (-1, 0, 1)); return th[k] + (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1) * (th[1] - th[0]), P.amax(-1) > 2 * P.median(-1).values
    ap = (L3.STAVE.max() - L3.STAVE.min()).item(); du = min(.02, LAM / ap / 5); u = torch.arange(math.sin(math.radians(2)), .999, du, dtype=D); Z = torch.fft.fft(z, dim=-1); P = []
    for s in u.split(16):
        tau = L3.STAVE[None, :] * s[:, None] / c; y = torch.fft.ifft((Z[None] * torch.exp(-2j * math.pi * (f[None, None] + F0) * tau[..., None])).sum(1), dim=-1); P.append(L3.sm(y.abs() ** 2 + 0j).real)
    P = torch.cat(P).T; k = P.argmax(-1).clamp(1, len(u) - 2); a, b, d = (torch.log(P.gather(-1, (k + j)[:, None])[:, 0].clamp(min=1e-300)) for j in (-1, 0, 1)); return torch.asin((u[k] + (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1) * du).clamp(max=.9999)), P.amax(-1) > 2 * P.median(-1).values
