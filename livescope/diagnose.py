"""Why might the literal unit and the earlier strip model differ? Same lakes, same aim, same display settings, and the spread from lake to lake. Usage: python -I diagnose.py results/real_summary.npz"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import get_context
import numpy as np
SEEDS = range(10, 22)


def work(a):
    which, n = a; import sim as S, compare as Q, elements as E; f = f'results/diag_{which}_{n}.npy'
    if not os.path.exists(f):
        P, A = S.lake(n, rmax=44., slope=[.03, .05, .015][n % 3], fish=False)
        if which == 'earlier': S.MID = np.radians(72.); I = S.picture(S.echoes(P, A, 46.), Q.rr, Q.th)
        elif which == 'literal': I = E.run(E.Unit('lvs34', 72.), 'steered', P, A, 46.)
        elif which == 'literal67': I = E.run(E.Unit('lvs34', 67.5), 'steered', P, A, 46.)
        np.save(f + '.tmp.npy', np.log10(I + 1e-30).astype(np.float16)); os.replace(f + '.tmp.npy', f)
    return f


def grade(a):
    which, span = a; import compare as Q, fitted_tools as T; from teeth import top_edge; real = dict(np.load(sys.argv[1])); P = [10 * np.load(f'results/diag_{which}_{n}.npy').astype(np.float32) for n in SEEDS]; m, off, gain = T.level_fit(P[:3], span, real); L = T.cost(m['map'], real['map_a']); m = Q.summary(P, off, span, gain); U_ = top_edge(real['map_b']); one = [T.tooth(top_edge(Q.summary([p], off, span, gain)['map']), U_) for p in P]; h = [T.tooth(top_edge(Q.summary(q, off, span, gain)['map']), U_) for q in (P[:6], P[6:])]
    return f'{which}, span {span}', dict(practice_misfit=round(float(L), 3), sawtooth_12_lakes=T.tooth(top_edge(m['map']), U_), sawtooth_6_and_6=h, sawtooth_single_lakes=one, water_side_error_pct=T.marks(m, real)['water_side_blur_error_pct'], mud_side_error_pct=T.marks(m, real)['mud_side_blur_error_pct'], thickness_error_pct=T.marks(m, real)['blur_error_pct'], curve=np.round(top_edge(m['map'])[::2], 2).tolist())


if __name__ == '__main__':
    with get_context('spawn').Pool(4) as p:
        for f in p.imap_unordered(work, [(w, n) for w in ('earlier', 'literal', 'literal67', 'phased') for n in SEEDS]): pass
        O = {}
        for k, v in p.imap(grade, [(w, s) for s in (60, 80, 100) for w in ('earlier', 'literal', 'literal67', 'phased')]): O[k] = v; json.dump(O, open('results/diagnose.json', 'w'), indent=1); print(k, json.dumps(v), flush=True)
