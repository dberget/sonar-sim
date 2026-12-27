"""The designs that matter, beside the LVS34, all to one scale. Usage: python draw.py"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import core as K
OUT = np.array(K.OUT); BLUES = ['#0b3c6f', '#2a7fc9', '#e08a1e', '#7a3fa0']
D = [('lvs34_wired', 'LVS34 as Garmin wires it\n3 crossed strips, 12 lines'), ('extra_segments48', '1. Same strips, each cut in 4\n48 lines (colors = segments)'), ('extra_uneven_strips', '2. Six straight columns, flat face\n468 lines'), ('final2_sunflower_edge', '3. Scattered pieces\n468 lines'), ('extra_zigzag36', '4. Zigzag strips in the same X\n36 lines')]
fig, ax = plt.subplots(2, 5, figsize=(20, 10.2), gridspec_kw=dict(height_ratios=[2., 1]))
for j, (f, t) in enumerate(D):
    p = json.load(open(f'pieces/{f}.json'))['pieces']; a, s = ax[0, j], ax[1, j]; a.add_patch(Rectangle((-23.9, -80.85), 47.8, 161.7, fc='#eef1f4', ec='#445', lw=1.5)); s.add_patch(Polygon(OUT, fc='#eef1f4', ec='#445', lw=1.5))
    for q in p:
        c = BLUES[(q['listen_line'] // 4) % 4] if 'listen_line' in q else '#2a6fbb'; r = np.radians(q['facing_tilt_deg']); h = q['height'] * np.cos(r); a.add_patch(Rectangle((q['x'] - q['width'] / 2, q['y'] - h / 2), q['width'], h, fc=c, ec='none')); al = np.array([np.cos(r), -np.sin(r)]) * q['height'] / 2; ah = np.array([np.sin(r), np.cos(r)]) * 8; m = np.array([q['y'], q['z']]); s.add_patch(Polygon([m - al, m + al, m + al - ah, m - al - ah], fc=c, ec='none', alpha=.55))
    a.set_title(t, fontsize=14); a.set_xlim(-30, 30); a.set_ylim(-84, 84); a.set_aspect('equal'); a.set_xlabel('across, mm'); s.set_xlim(-86, 86); s.set_ylim(-82, 8); s.set_aspect('equal'); s.set_xlabel('along the fan, mm (water is up)')
ax[0, 0].set_ylabel('looking into the window, mm'); ax[1, 0].set_ylabel('from the side, mm'); fig.suptitle('468 pieces every time, in the same 161.7 x 77.5 x 47.8 mm shell, all to one scale. Simulated designs; 8 mm piece depth is a guess', fontsize=15); plt.tight_layout(); plt.savefig('winners_to_scale.png', dpi=75)
