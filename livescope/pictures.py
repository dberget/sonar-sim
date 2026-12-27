"""Draws the model's forward screen (simulated only) and, if given real frames, a side by side into a folder outside the repo.
Usage: python -I pictures.py [<real frame png> <its x0,px,y0,py> <real_summary.npz> <out folder>]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import sim as S, compare as Q
from measure import RAMP, PB, DP
from teeth import top_edge, X
CM = LinearSegmentedColormap.from_list('copper', RAMP / 255)


def pane(a, L, title, z=Q.ZOOMS[0]):
    px, py, x0 = z[:3]; y0 = z[3] if len(z) > 3 else py + 1; a.imshow(L, cmap=CM if L.ndim == 2 else None, vmin=0, vmax=1, extent=(-x0 / px, (L.shape[1] - x0) / px, (L.shape[0] - y0) / py + 1, 1 - y0 / py), aspect='auto'); a.set(title=title, ylabel='depth, ft'); a.set_xlim(-x0 / px, (1256 - x0) / px)


if __name__ == '__main__':
    S.MID = np.radians(72.); d = json.load(open('results/fitted_steered.json'))['steered']['fitted_on_practice']; f = 'results/scene.npy'
    if not os.path.exists(f): P, A = S.lake(101, rmax=Q.RMAX - 1, slope=.035, depth=12.4 * .3048); np.save(f, np.log10(S.picture(S.echoes(P, A, Q.RMAX), Q.rr, Q.th) + 1e-30).astype(np.float16))
    L = Q.screen(10 * np.load(f).astype(np.float32), Q.ZOOMS[0], d['offset_dB'], d['span_dB'], d['distance_gain'])
    
    fig, a = plt.subplots(figsize=(13, 4)); pane(a, L, 'Simulated LiveScope Plus LVS34, one ping: mud bottom, bait school, two stumps'); a.set_xlabel('feet ahead of the unit. Simulation only, not a Garmin recording'); plt.tight_layout(); plt.savefig('simulated_lvs34.png', dpi=110); plt.close()
    if len(sys.argv) > 1:
        from PIL import Image
        z = [float(v) for v in sys.argv[2].split(',')]; R = np.asarray(Image.open(sys.argv[1]).convert('RGB'))[:318]; r = dict(np.load(sys.argv[3])); fig, a = plt.subplots(2, 2, figsize=(17, 9)); pane(a[0, 0], R, 'Real LVS34 (screen recording, YouTube tprTu07KvJg)', (z[1], z[3], z[0], z[2])); pane(a[0, 1], L, 'Simulated LVS34')
        a[1, 0].plot(X, top_edge(r['map_a']), 'k--', label='real, practice half'); a[1, 0].plot(X, top_edge(r['map_b']), 'k', label='real, held-out half')
        for k, n, c in (('steered', 'LVS34 model, aim fitted', 'tab:red'), ('phased', 'rival: fully phased', 'tab:blue'), ('old', 'old 64-element guess', 'tab:green')): a[1, 0].plot(X, top_edge(np.load(f'results/fitted_{k}.npz')['map']), color=c, label=n)
        for s in (27, 49.5): a[1, 0].axvline(s, color='gray', ls=':')
        a[1, 0].set(title='Blur on the water side of the bottom', xlabel='degrees below level', ylabel='degrees', ylim=(0, 2.5)); a[1, 0].legend()
        m = np.load('results/fitted_steered.npz')['map']; a[1, 1].imshow(np.hstack([r['map_b'], m]), origin='lower', aspect='auto', cmap='nipy_spectral', vmax=.7, extent=(-15, 45, PB[0], PB[-1])); a[1, 1].set(title='Smear around the bottom: real held-out (left), simulated (right)', ylabel='degrees below level', xticks=[]); plt.tight_layout(); plt.savefig(os.path.join(sys.argv[4], 'side_by_side.png'), dpi=75)
