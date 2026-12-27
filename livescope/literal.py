"""Scores the literal 468-element unit against the real clip under both signal schemes. Same six lakes, same reader, plain mud bottom.
Fitted on the practice half: screen contrast and brightness for each case, nothing else. Aim is tried at three values and all three are reported: 62.5 (the fan lines on the real screen), 67.5 (Garmin's forward-mount drawing), 72 (what the seams in the clip suggest).
Usage: python -I literal.py results/real_summary.npz"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import get_context
import numpy as np


def one(a):
    import compare as Q, fitted_tools as T; from teeth import top_edge
    kind, aim = a; real = dict(np.load(sys.argv[1])); P = [10 * np.load(f'results/el_lvs34_{kind}_{aim}_{n}.npy').astype(np.float32) for n in range(10, 16)]; best = None; U_ = top_edge(real['map_b'])
    for span in (50, 60, 80, 100, 120):
        m, off, gain = T.level_fit(P[:3], span, real); c = T.cost(m['map'], real['map_a'])
        if best is None or c < best[0]: best = (c, span, off, gain)
    c, span, off, gain = best; m = Q.summary(P, off, span, gain); np.savez(f'results/literal_{kind}_{aim}.npz', **m); return f'{kind}, aim {aim}', dict(fitted_on_practice=dict(span_dB=span, offset_dB=round(float(off), 1), distance_gain=gain), practice_misfit=round(float(c), 3), held_out=T.marks(m, real), sawtooth_lake_by_lake=[T.tooth(top_edge(Q.summary([p], off, span, gain)['map']), U_) for p in P])


if __name__ == '__main__':
    jobs = [('steered', '62.5'), ('steered', '67.5'), ('steered', '72'), ('phased', '67.5')]
    with get_context('spawn').Pool(4) as p:
        O = {}
        for k, v in p.imap(one, jobs): v['sawtooth_lake_by_lake_mean'] = round(float(np.mean(v['sawtooth_lake_by_lake'])), 2); O[k] = v; json.dump(O, open('results/literal.json', 'w'), indent=1); print(k, json.dumps(v), flush=True)
