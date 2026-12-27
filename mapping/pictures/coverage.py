"""Top-down picture of row.py's result: share of fish found by angle and distance for three receiver layouts. Darker = more fish found. Run from mapping/: python pictures/coverage.py"""
import json, math
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Wedge
O = json.load(open('results/results_row.json')); AZ = [0, 1, 2, 4, 7, 10]; cm = LinearSegmentedColormap.from_list('b', ['#eef4fb', '#9cc3ea', '#3d82cc', '#0b3f7c']); P = [('now: 6 stacked, long strips', 'Today: 6 long strips, stacked'), ('6 side by side, 8 mm tall, aimed out', '6 short strips, side by side'), ('12 side by side, 8 mm tall, aimed out', '12 short strips, side by side')]
plt.rcParams['font.family'] = ['Avenir Next', 'Helvetica', 'DejaVu Sans']; fig, ax = plt.subplots(1, 3, figsize=(13, 8.2), facecolor='white')
for a, (k, t) in zip(ax, P):
    for d, r0, r1 in (('10', 24, 41), ('15', 41.4, 58)):
        f = O[f'{d} m | {k}']['found']
        for g in np.arange(-10, 10, .25): a.add_patch(Wedge((0, 0), r1, 90 + g, 90 + g + .27, width=r1 - r0, color=cm(np.interp(abs(g + .125), AZ, f) / 100), lw=0))
        rm = (r0 + r1) / 2
        for g, i in ((0, 0), (-4, 3), (4, 3), (-8.4, 5), (8.4, 5)): v = f[i]; x = math.radians(g); a.text(rm * math.sin(x), rm * math.cos(x), f'{v:.0f}%', ha='center', va='center', fontsize=12 if i == 0 else 10.5, color='white' if v > 55 else '#1c2b3a', weight='semibold')
    for g in (-10, 10): x = math.radians(g); a.plot([0, 24 * math.sin(x)], [0, 24 * math.cos(x)], color='#c9d2db', lw=1)
    a.plot(0, 0, '^', ms=13, color='#1c2b3a'); a.text(0, -3.4, 'boat', ha='center', fontsize=10.5, color='#4a5a6a'); a.set_title(t, fontsize=14, weight='bold', color='#1c2b3a', pad=10); a.set_xlim(-11.5, 11.5); a.set_ylim(-6, 60); a.set_aspect(.62); a.axis('off')
ax[0].text(-9.6, 32.5, '33 ft', ha='center', fontsize=11, color='#4a5a6a'); ax[0].text(-11.3, 51.5, '49 ft', ha='center', fontsize=11, color='#4a5a6a')
fig.suptitle('Where each receiver finds fish, seen from above', fontsize=19, weight='bold', color='#1c2b3a', x=.5, y=.985); fig.text(.5, .925, "The whole wedge is 20° wide, the same as LiveScope's side-to-side view (stretched sideways here). Numbers are the share of fish found at the center, 4° and 10° off.", ha='center', fontsize=11.5, color='#4a5a6a'); fig.text(.5, .025, 'Simulated. 40 lakes at each distance, so give or take about 8 points. Boat drifting slowly, one swimming fish, about 5% false alarms.', ha='center', fontsize=10.5, color='#4a5a6a'); fig.subplots_adjust(left=.02, right=.98, top=.87, bottom=.05, wspace=.02); fig.savefig('pictures/coverage-top-view.png', dpi=130)
