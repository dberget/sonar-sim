"""Everyone's best ideas against everyone's worst attacks. One process per lake; every design sees the same lakes."""
import json, math, os, sys, time, itertools
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
CG = json.load(open('cg_layouts.json')); H = 1500 / 455e3 / 2 * 1000
LAY = {'6 receivers, close (8 mm)': [i * 1.644 for i in range(6)], '6 receivers, wide (40 mm, ChatGPT)': CG['6x40.5'], '4 receivers, wide (24 mm, ChatGPT)': [0., 10., 18.25, 24.5], '12 receivers, very wide (120 mm, ChatGPT)': CG['12x120']}
B = dict(mirror=-.98, baffle=1., gain=0., phase=0., cross=0.); N = dict(gain=1.5, phase=8., cross=.126); BAD = dict(gain=3., phase=40., cross=.126)
CASES = {'glassy mirror, perfect receivers': (B, None, .5, .1), 'glassy mirror, flawed receivers': (B | N, None, .5, .1), 'glassy mirror, flawed receivers, upward sound blocked': (B | N | dict(baffle=.032), None, .5, .1), 'glassy mirror, badly flawed receivers, upward sound blocked': (B | BAD | dict(baffle=.032), None, .5, .1), '10 cm waves, flawed receivers, upward sound blocked, roll error 0.3 deg': (B | N | dict(baffle=.032), .1, 3., .3)}
def job(a):
    cn, ln, seed = a; import lake3d as L3, hard, cross_core as X; torch.set_num_threads(1); cfg, chop, ra, rerr = CASES[cn]; hard.CFG.clear(); hard.CFG.update(cfg); mm = LAY[ln]
    L3.STAVE = torch.tensor(mm, dtype=torch.float64) / 1000; L3.M = hard.M = len(mm); L3.ping, L3.angles, L3.Q = hard.ping, X.beams, True; L3.METHODS.clear(); L3.METHODS['m'] = ('beam', 'mvdr' if 'close' in ln else 'plain')
    o, T, Ln = L3.one_pass(seed, 4., 'hump', chop, 1., ra, rerr); return cn, ln, o['m'], T, Ln
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); n = int(sys.argv[1]); seeds = range(100, 100 + int(sys.argv[2])); t0 = time.time(); R = {}; O = {}
    with mp.get_context('spawn').Pool(n) as p:
        for cn, ln, E, T, Ln in p.imap_unordered(job, list(itertools.product(CASES, LAY, seeds))): R.setdefault((cn, ln), []).append((E.clone(), T.clone(), Ln.clone()))
    import lake3d as L3
    for cn in CASES:
        print('==', cn, flush=True)
        for ln in LAY:
            r = R[cn, ln]; L3.METHODS.clear(); L3.METHODS['m'] = 0; t = L3.table([({'m': a}, b, c) for a, b, c in r]); O[cn + ' | ' + ln] = t; v = t['m']; print(f'   {ln:44s}', {k: v[k] for k in ('err_cm', 'err_far_cm', 'err_on_structure_cm', 'worst10_cm')}, flush=True)
        print('   depth line under the boat only', {k: t['depth line under the boat only'][k] for k in ('err_cm', 'err_far_cm', 'err_on_structure_cm', 'worst10_cm')})
    json.dump(O, open('results_final.json', 'w'), indent=1); print('DONE', round(time.time() - t0), 's')
