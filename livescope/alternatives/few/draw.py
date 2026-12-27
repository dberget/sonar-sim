"""The few-line designs to one scale beside the LVS34. Each color is one pair of receive lines within a strip. Usage: python draw.py"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import flex as X
OUT = np.array(X.K.OUT); CL = ['#0b3c6f', '#e08a1e', '#2a9d8f', '#b23a48', '#7a3fa0', '#8a8d1f', '#4a90d9', '#555555']
D = [('lvs34_pairs6', 'LVS34 (Garmin)\n6 lines if wired in pairs'), ('segments2_12', 'Strips cut in 2\n12 lines'), ('full24', 'Strips cut in 4\n24 lines'), ('full48', 'Strips cut in 6\n36 lines'), ('side48', 'Cut in 4 + 2 columns\n48 lines, left-right'), ('forward16', 'All strips face forward\n12 lines, left-right, part fan')]
fig, ax = plt.subplots(2, len(D), figsize=(21, 9.6), gridspec_kw=dict(height_ratios=[2., 1]))
for j, (f, t) in enumerate(D):
    p = json.load(open(f'pieces/{f}.json'))['pieces']; a, s = ax[0, j], ax[1, j]; a.add_patch(Rectangle((-23.9, -80.85), 47.8, 161.7, fc='#eef1f4', ec='#445', lw=1.5)); s.add_patch(Polygon(OUT, fc='#eef1f4', ec='#445', lw=1.5)); nc = max(q['column'] for q in p) + 1
    for q in p:
        c = CL[(q['segment'] * nc + q['column']) % 8]; r = np.radians(q['facing_tilt_deg']); h = q['height'] * np.cos(r); a.add_patch(Rectangle((q['x'] - q['width'] / 2, q['y'] - h / 2), q['width'], h, fc=c, ec='none')); al = np.array([np.cos(r), -np.sin(r)]) * q['height'] / 2; ah = np.array([np.sin(r), np.cos(r)]) * 8; m = np.array([q['y'], q['z']]); s.add_patch(Polygon([m - al, m + al, m + al - ah, m - al - ah], fc=c, ec='none', alpha=.55))
    a.set_title(t, fontsize=14); a.set_xlim(-28, 28); a.set_ylim(-84, 84); a.set_aspect('equal'); a.set_xlabel('across, mm'); s.set_xlim(-86, 86); s.set_ylim(-82, 8); s.set_aspect('equal'); s.set_xlabel('along the fan, mm (water is up)')
ax[0, 0].set_ylabel('looking into the window, mm'); ax[1, 0].set_ylabel('from the side, mm'); fig.suptitle('468 pieces every time, same 161.7 x 77.5 x 47.8 mm shell, one scale. Each color within a strip is one pair of receive lines. Simulated; 8 mm depth is a guess', fontsize=14); plt.tight_layout(); plt.savefig('few_lines_to_scale.png', dpi=72)
