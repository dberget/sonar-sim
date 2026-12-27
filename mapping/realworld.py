"""Layouts people really build, beside ours, in gauntlet.py's exam: four kinds of lake, normal and rough treatment, 20 mm visor. Also answers: is a tall unit enough by itself at 450 kHz?
Sources: EdgeTech 6205 manual (10 receivers half a wavelength apart), US patent 5953287 (4 receivers 3.5, 3 and 2 wavelengths apart), an EEVblog sonar engineer's "three unevenly spaced" (his spacing is not given, so 3 uneven over 28 mm is our guess).
All run through OUR processing, so this tests the layouts, not the products. Usage: python realworld.py <processes> <lakes per kind>"""
import collections, json, math, os, sys, time, types
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weird.py')).read(); _old = "MM = [0, 1.7, 3.4, 6.75, 10, 13, 21.5, 31, 40.5, 60, 90, 140, 210, 300]"; assert _old in _src
W = types.ModuleType('weird'); W.__file__ = 'weird.py'; sys.modules['weird'] = W; exec(compile(_src.replace(_old, "MM = [0, 1.7, 3.4, 4.95, 6.75, 8.25, 10, 11.5, 13, 14.85, 21.5, 28, 31, 40.5, 56, 60, 84, 90, 112, 140, 210, 300]"), 'weird.py', 'exec'), W.__dict__)   # same simulator, more receiver spots
import gauntlet as G
POS = {'our plan: 6 over 40 mm': [0, 6.75, 13, 21.5, 31, 40.5], 'survey style: 10 at half a wavelength, 15 mm': [0, 1.7, 3.4, 4.95, 6.75, 8.25, 10, 11.5, 13, 14.85], 'oil tank patent: 4 over 28 mm': [0, 11.5, 21.5, 28], 'towfish style: 3 uneven over 28 mm': [0, 11.5, 28], '3 uneven over 60 mm': [0, 21.5, 60], '3 uneven over 140 mm (our winner)': [0, 21.5, 140], '4 uneven over 140 mm': [0, 10, 40.5, 140], '6 uneven over 140 mm': [0, 6.75, 21.5, 40.5, 84, 140], '6 even over 140 mm': [0, 28, 56, 84, 112, 140], '6 uneven over 300 mm': [0, 10, 31, 84, 140, 300]}
SND = {'450': [450], '210': [210], '330+450+570': [330, 450, 570]}; DS = [((p, s), W.same(P, S)) for p, P in POS.items() for s, S in SND.items()]
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); n = int(sys.argv[2]); t0 = time.time(); log = 'results/realworld_rows.jsonl'; rows = [json.loads(q) for q in open(log)] if os.path.exists(log) else []; had = {tuple(r['id']) for r in rows}; todo = [(sn, 3000 + 40 * i + j, .02, mean, DS) for j in range(n) for mean in (False, True) for i, sn in enumerate(G.SCN) if (sn, 3000 + 40 * i + j, mean) not in had]; keep = open(log, 'a')
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for k, (a, out) in enumerate(zip(todo, p.imap(G.exam, todo))):
            r = dict(id=[a[0], a[1], a[3]], err=[[list(q[3]), [round(v, 3) for v in q[4].tolist()]] for q in out]); rows.append(r); keep.write(json.dumps(r) + '\n'); keep.flush()
            if k % 12 == 11: print(k + 1, 'of', len(todo), f'{(time.time() - t0) / 60:.0f} min', flush=True)
    X = collections.defaultdict(list); [X[r['id'][2], r['id'][0], tuple(k)].append(torch.tensor(e)) for r in rows for k, e in r['err']]; st = lambda m, sn, k: G.stats(torch.stack(X[m, sn, k])); T = {k: {m: {sn: st(m, sn, k) for sn in G.SCN} for m in (False, True)} for k, _ in DS}; worst = lambda k, m: max(map(G.points, T[k][m].values()))
    print('Penalty on the worst kind of lake, lower is better: normal | rough treatment || rough treatment, typical/worst 5% cm and misses over 50 cm, by lake: ' + ', '.join(G.SCN))
    for k in sorted(T, key=lambda k: worst(k, True)): print(f"  {k[0]:46s} {k[1]:12s} {worst(k, False):6.1f} | {worst(k, True):6.1f} ||", ' | '.join(f"{v['typical_cm']:3d}/{v['worst5_cm']:3d} {v['misses_pct']:4.1f}%" for v in T[k][True].values()))
    json.dump({' @ '.join(k): {('rough' if m else 'normal'): v for m, v in d.items()} for k, d in T.items()}, open('results/results_realworld.json', 'w'), indent=1); print('DONE')
