"""Published layouts (patent examples and a survey sonar manual) beside our candidates: same lakes, same flaws, every array tilted 30 degrees down."""
import json, math, os, sys, time, itertools
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
D, Cx = torch.float64, torch.complex128; TA = math.radians(30); CG = json.load(open('cg_layouts.json')); LM = 1480 / 450e3 * 1000
LAY = {'Navico patent, 2 receivers': ([0, LM / 2], 'phase'), 'Navico patent, 3 rows': ([0, LM * 2 / 3, LM * 2], 'phase'), 'EdgeTech manual, 10 receivers': ([i * LM / 2 for i in range(10)], 'mvdr'), 'ours, 6 close together': ([i * LM / 2 for i in range(6)], 'mvdr'), 'ours, 6 spread over 40 mm': (CG['6x40.5'], 'delay')}
B = dict(mirror=-.98, baffle=1., gain=1.5, phase=8., cross=.126)
CASES = {'no surface bounce, perfect receivers': (dict(mirror=0., baffle=1., gain=0., phase=0., cross=0.), None, .5, .1), 'glassy mirror, flawed receivers': (B, None, .5, .1), '10 cm waves, flawed receivers, roll error 0.3 deg': (B, .1, 3., .3), 'same waves, upward sound blocked 15 dB': (B | dict(baffle=.032), .1, 3., .3)}
def est(z, how):
    import lake3d as L3
    S = L3.STAVE; M = len(S); k0 = 2 * math.pi / L3.LAM; n, how = how[2], how[1]; lo = math.radians(2) - TA; hi = math.radians(88) - TA; pr = lambda a, b: L3.sm(z[a] * z[b].conj()); pw = lambda a: L3.sm(z[a].abs() ** 2 + 0j).real
    if how == 'phase':
        s = -torch.angle(pr(0, 1)) / (k0 * S[1])
        if M > 2: w = k0 * S[2]; p = torch.angle(pr(0, 2)); s = (-p + 2 * math.pi * torch.round((s * w + p) / (2 * math.pi))) / w
        return torch.asin(s.clamp(-1, 1)) + TA, (pr(0, M - 1).abs() / (pw(0) * pw(M - 1)).sqrt().clamp(min=1e-30) > .75) & (s.abs() < 1)
    if how == 'mvdr':
        th = torch.arange(lo, hi, math.radians(1.), dtype=D); A = torch.exp(1j * k0 * S[:, None] * torch.sin(th)[None]); R = L3.sm(z[:, None] * z[None].conj()).permute(2, 0, 1); tr = R.diagonal(dim1=-2, dim2=-1).real.mean(-1); P = 1 / torch.einsum('ma,tmn,na->ta', A.conj(), torch.linalg.inv(R + (.05 * tr + 1e-30)[:, None, None] * torch.eye(M, dtype=D)), A).real.clamp(min=1e-30)
    else:
        u = torch.arange(math.sin(lo), math.sin(hi), L3.LAM / S.max().item() / 5, dtype=D); th = torch.asin(u); f = torch.fft.fftfreq(L3.NR, 1 / L3.FS, dtype=D); Z = torch.fft.fft(z, dim=-1); P = []
        for s in u.split(16): P.append(L3.sm(torch.fft.ifft((Z[None] * torch.exp(-2j * math.pi * (f[None, None] + L3.F0) * (S[None] * s[:, None] / L3.c)[..., None])).sum(1), dim=-1).abs() ** 2 + 0j).real)
        P = torch.cat(P).T
    k = P.argmax(-1).clamp(1, len(th) - 2); a, b, d = (torch.log(P.gather(-1, (k + j)[:, None])[:, 0].clamp(min=1e-300)) for j in (-1, 0, 1)); g = (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1); return th[k] + g * (th[(k + 1)] - th[k]) + TA, P.amax(-1) > 2 * P.median(-1).values
def job(a):
    cn, ln, seed = a; import lake3d as L3, hard2; torch.set_num_threads(1); cfg, chop, ra, rerr = CASES[cn]; hard2.CFG.clear(); hard2.CFG.update(cfg); mm, how = LAY[ln]
    L3.STAVE = torch.tensor(mm, dtype=D) / 1000; L3.M = hard2.M = len(mm); L3.ping, L3.angles, L3.Q = hard2.ping, est, True; L3.METHODS.clear(); L3.METHODS['m'] = ('beam', how, 0); o, T, Ln = L3.one_pass(seed, 4., 'hump', chop, 1., ra, rerr); return cn, ln, o['m'], T, Ln
if __name__ == '__main__':
    import torch.multiprocessing as mp, lake3d as L3; mp.set_sharing_strategy('file_system'); seeds = range(100, 100 + int(sys.argv[2])); R = {}; O = {}; t0 = time.time()
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for cn, ln, E, T, Ln in p.imap_unordered(job, list(itertools.product(CASES, LAY, seeds))): R.setdefault((cn, ln), []).append((E.clone(), T.clone(), Ln.clone()))
    for cn in CASES:
        print('==', cn, flush=True)
        for ln in LAY:
            L3.METHODS.clear(); L3.METHODS['m'] = 0; t = L3.table([({'m': a}, b, c) for a, b, c in R[cn, ln]]); O[cn + ' | ' + ln] = t; print(f'   {ln:34s}', {k: t['m'][k] for k in ('covered_pct', 'err_cm', 'err_far_cm', 'err_on_structure_cm', 'worst10_cm')}, flush=True)
        print('   depth line under the boat only', {k: t['depth line under the boat only'][k] for k in ('err_cm', 'err_far_cm', 'err_on_structure_cm', 'worst10_cm')})
    json.dump(O, open('results_consumer.json', 'w'), indent=1); print('DONE', round(time.time() - t0), 's')
