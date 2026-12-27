"""The same lake through three builds: LVS34, LVS32 and our 6 squares. Brightness is set separately for each, so compare sharpness, not loudness. Usage: python -I three_units.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import compare as Q
from pictures import CM
fig, a = plt.subplots(4, 1, figsize=(13, 15))
for x, (f, t) in zip(a, (('lvs34_steered_67.5', 'LVS34 build, pitch-steered: 3 x 156 elements'), ('lvs34_phased_67.5', 'Same 468 elements, every one on its own channel'), ('lvs32_steered_67.5', 'LVS32 build, pitch-steered: 3 x 96 elements (layout guessed)'), ('ours6_phased_10', 'Our 6 squares in a row: no height information, so each echo is smeared over every depth. It tells left from right instead'))):
    I = 10 * np.load(f'results/el_{f}_101.npy').astype(np.float32); z = Q.ZOOMS[0]; v = Q.screen(I, z, -400, 1000, 30) * 1000 - 400; top = np.percentile(v[v > -390], 99.7); L = np.clip((v - top + 55) / 55, 0, 1); px, py, x0 = z; x.imshow(L, cmap=CM, vmin=0, vmax=1.05, extent=(-x0 / px, (1256 - x0) / px, 317 / py, -1 / py), aspect='auto'); x.set_title(t, fontsize=11); x.set_ylabel('depth, ft')
a[-1].set_xlabel('feet ahead. Simulation only: mud bottom, bait school at 19 ft, stumps at 29 and 41 ft. 55 dB shown'); plt.tight_layout(); plt.savefig('three_units_same_lake.png', dpi=85)
