"""Can ONE receiver channel map the bottom if a foam visor blocks the surface bounce? The pitch-steered bar sends each pitch to a different angle, so pitch tells direction. Usage: python onewire.py <processes> <lakes>"""
import json, math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import mad as A, lake3d as L3
D, C = A.D, A.C; CS = {f'{n}, {v}': dict(A.CASES[k], visor=w) for n, k in (('calm', list(A.CASES)[0]), ('weeds + waves', list(A.CASES)[2])) for v, w in (('no visor', 0.), ('20 mm visor', .02), ('40 mm visor', .04))}; CS['weeds + waves, 20 mm visor, harsh checks'] = dict(CS['weeds + waves, 20 mm visor'], harsh=1); CS['calm, 20 mm visor, harsh checks'] = dict(CS['calm, 20 mm visor'], harsh=1); AL = list(range(11))
def job(a):
    cn, seed = a; cfg = CS[cn]; H = cfg.get('harsh', 0); lake = L3.Lake(seed, 4., 'hump'); g = L3.G(seed + 991); gg = L3.G(seed + 5); u = lambda *s: torch.rand(*s, generator=gg, dtype=D) * 2 - 1; flaw = 10 ** ((1.5 if H else 1) * u(8, 11) / 20) * torch.exp(1j * math.radians(8 if H else 5) * u(8, 11)); res = []
    for i in range(6):
        bx = 2 + 5.2 * i; ro = math.radians(1.5) * math.sin(2.1 * i + seed); zs = .5 + .02 * math.sin(1.7 * i); x = A.scene(lake, bx, zs, ro, cfg, g, 60000 if H else 30000) * flaw[..., None]; xt = .126j if H else .1j; y = x[:6].clone(); y[1:] += xt * x[:5]; y[:5] += xt * x[1:6]; x = torch.cat([y, x[6:]]); a_, b_ = int(28 / A.c * A.FS), int(32 / A.c * A.FS); sig = math.sqrt(x[0, 3, a_:b_].abs().pow(2).quantile(.3).item() / .357 * 10 ** (-cfg['snr'] / 10)); nz = torch.randn(8, 11, A.NR, dtype=C, generator=g); re = ro + (math.radians(.5) * (-1) ** seed if H else math.radians(.1) * torch.randn(1, generator=g, dtype=D).item()); ze = zs + cfg['zerr'] * torch.randn(1, generator=g, dtype=D).item(); T = A.truth(lake, bx, zs)
        Y = lambda b: x + nz * sig * math.sqrt(len(b)); P = lambda w, ch: A.pitch(Y(AL), w, ch, AL, re, ze, sig ** 2 * 11); o = {'6 channels: our plan, 450 kHz': A.array(Y([3]), [0, 1, 2, 3, 4, 5], [3], re, ze), '6 channels: 270 + 330 + 390 + 450': A.array(Y([0, 1, 2, 3]), [0, 1, 2, 3, 4, 5], [0, 1, 2, 3], re, ze), '2 channels: 40 mm apart, 270 + 630 + 750': A.array(Y([0, 6, 8]), [0, 5], [0, 6, 8], re, ze), '2 channels: 40 mm apart, full sweep': A.array(Y(AL), [0, 5], AL, re, ze), '1 channel: pitch-steered bar': P(A.BL, 6), '1 channel: random plastic mask': P(A.MK, 7)}; o['3 channels: pitch bar + 2 receivers, full sweep'] = o['1 channel: pitch-steered bar'] + o['2 channels: 40 mm apart, full sweep']
        for k, s in o.items(): res.append((cn, k, (A.Z[s.argmax(1)] - T).float(), (A.track(s) - T).float()))
    return res
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); R = {}; O = {}; t0 = time.time()
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for out in p.imap_unordered(job, [(cn, s) for s in range(840, 840 + int(sys.argv[2])) for cn in CS]):
            for cn, k, a, b in out: R.setdefault((cn, k), []).append((a.clone(), b.clone()))
    for cn in CS:
        print('==', cn, f'{time.time() - t0:.0f} s')
        for k in [q[1] for q in R if q[0] == cn]: a, b = (torch.stack(v) for v in zip(*R[cn, k])); r = O[cn + ' | ' + k] = dict(raw=A.stats(a), tracked=A.stats(b), tracked_far=A.stats(b[:, A.RC > 15])); print(f'  {k:50s}', *[f"{n} {v['typical_cm']:3d}/{v['worst10_cm']:3d} cm {v['misses_pct']:4.1f}% |" for n, v in r.items()])
    json.dump(O, open('results/results_onewire.json', 'w'), indent=1); print('DONE')
