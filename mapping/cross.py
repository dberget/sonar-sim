"""ChatGPT's receiver layouts and mine, same lakes, same surface bounce. Every layout uses full time-delay beams; mine also gets its adaptive method."""
import json, math, sys, time, torch, lake3d as L3, hard
torch.set_num_threads(3); D, Cx, NR, FS = torch.float64, torch.complex128, L3.NR, L3.FS; c, F0, LAM = L3.c, L3.F0, L3.LAM; CG = json.load(open('cg_layouts.json')); f = torch.fft.fftfreq(NR, 1 / FS, dtype=D)
LAY = {'mine: 6 close together (8 mm)': [i * LAM * 500 for i in range(6)], 'ChatGPT: 6 spread over 40 mm': CG['6x40.5'], 'ChatGPT: 12 spread over 120 mm': CG['12x120'], 'survey-style: 10 close together (15 mm)': CG['10x0']}
def beams(z, how):
    if how[1] == 'mvdr':
        M = L3.M; el = L3.ELS; S = torch.exp(2j * math.pi / LAM * L3.STAVE[:, None] * torch.sin(el)[None]); R = L3.sm(z[:, None] * z[None].conj()).permute(2, 0, 1); tr = R.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        P = 1 / torch.einsum('ma,tmn,na->ta', S.conj(), torch.linalg.inv(R + (.05 * tr + 1e-30)[:, None, None] * torch.eye(M, dtype=D)), S).real.clamp(min=1e-30); u = torch.sin(el); ok = el > math.radians(2); P = P[:, ok]; th = el[ok]; k = P.argmax(-1).clamp(1, len(th) - 2); a, b, d = (torch.log(P.gather(-1, (k + j)[:, None])[:, 0]) for j in (-1, 0, 1)); return th[k] + (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1) * (th[1] - th[0]), P.amax(-1) > 2 * P.median(-1).values
    ap = (L3.STAVE.max() - L3.STAVE.min()).item(); du = min(.02, LAM / ap / 5); u = torch.arange(math.sin(math.radians(2)), .999, du, dtype=D); Z = torch.fft.fft(z, dim=-1); P = []
    for s in u.split(16):
        tau = L3.STAVE[None, :] * s[:, None] / c; y = torch.fft.ifft((Z[None] * torch.exp(-2j * math.pi * (f[None, None] + F0) * tau[..., None])).sum(1), dim=-1); P.append(L3.sm(y.abs() ** 2 + 0j).real)
    P = torch.cat(P).T; k = P.argmax(-1).clamp(1, len(u) - 2); a, b, d = (torch.log(P.gather(-1, (k + j)[:, None])[:, 0].clamp(min=1e-300)) for j in (-1, 0, 1)); return torch.asin((u[k] + (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1) * du).clamp(max=.9999)), P.amax(-1) > 2 * P.median(-1).values
L3.ping, L3.angles, L3.Q = hard.ping, beams, True; O = {}; t0 = time.time()
CASES = {'no surface bounce (what ChatGPT simulated)': hard.P0, 'glassy mirror surface': hard.P0 | dict(mirror=-.98), 'glassy mirror, upward sound blocked 15 dB': hard.P0 | dict(mirror=-.98, baffle=.032)}
for cn, cfg in CASES.items():
    hard.CFG.clear(); hard.CFG.update(cfg); print('==', cn, flush=True)
    for ln, mm in LAY.items():
        L3.STAVE = torch.tensor(mm, dtype=D) / 1000; L3.M = hard.M = len(mm); L3.METHODS.clear(); L3.METHODS['delay beams'] = ('beam', 'plain')
        if not ln.startswith('ChatGPT'): L3.METHODS['adaptive'] = ('beam', 'mvdr')
        T = L3.table([L3.one_pass(s, 4., 'hump', None, 1., .5, .1) for s in range(60, 64)]); O[cn + ' | ' + ln] = T
        for m, v in T.items():
            if not m.startswith('depth'): print(f'   {ln:42s} {m:12s}', {k: v[k] for k in ('err_cm', 'err_far_cm', 'err_on_structure_cm', 'worst10_cm')}, round(time.time() - t0), 's', flush=True)
    json.dump(O, open('results_cross.json', 'w'), indent=1)
print('DONE')
