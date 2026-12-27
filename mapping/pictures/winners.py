"""design.py's winners drawn to scale with the share of fish found on 50 unseen lakes. Run from mapping/: python pictures/winners.py"""
import json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
O = json.load(open('results/results_design.json')); P = [('our old way: 6 stacked, 45 mm strips', 'Old way: 6 long strips'), ('6 in a row, 8 mm squares', 'First guess: 6 squares'), ('search: 2 channels, row', 'Best 2'), ('search: 3 channels, row', 'Best 3'), ('search: 4 channels, row', 'Best 4'), ('search: 6 channels, row', 'Best 6'), ('search: 8 channels, row', 'Best 8'), ('search: 12 channels, row', 'Best 12')]
plt.rcParams['font.family'] = ['Avenir Next', 'DejaVu Sans']; fig, ax = plt.subplots(2, 4, figsize=(14, 6.4), facecolor='white'); ink, mute = '#1c2b3a', '#5a6a7a'
for a, (k, t) in zip(ax.flat, P):
    E = O[k]['design'][1]; f = O[k]['found']; x0 = min(e[0] for e in E); x1 = max(e[0] + e[2] for e in E); off = 10 - (x0 + x1) / 2
    a.add_patch(Rectangle((0, 0), 80, 32, fc='#f1f4f7', ec='#c9d2db', lw=1))
    for x, y, w, h in E: a.add_patch(Rectangle(((x + off) * 4 + .25, y * 4 + .25), w * 4 - .5, h * 4 - .5, fc='#2a6fbb', ec='none'))
    a.set_xlim(-1, 81); a.set_ylim(33, -1); a.set_aspect('equal'); a.axis('off'); a.set_title(t, fontsize=14, weight='bold', color=ink, loc='left', pad=8); a.text(0, 43, f'{sum(f) / 4:.0f}% found', fontsize=17, weight='bold', color=ink); a.text(0, 50.5, f'{f[0]:.0f}% straight ahead, {f[3]:.0f}% at 10° off', fontsize=11, color=mute)
fig.suptitle('The receivers the search liked best', x=.035, y=.985, ha='left', fontsize=20, weight='bold', color=ink); fig.text(.035, .895, 'Blue: receiver strips, to scale on a face 80 mm wide and 32 mm tall (about 3 by 1¼ inches). Found: average over 0°, 3°, 6° and 10° off center.', fontsize=11.5, color=mute); fig.text(.035, .02, 'Simulated. 50 unseen lakes, so give or take about 5 points. Fish 8 inches and up, near the bottom, 33 and 49 ft away, about 5% false alarms.', fontsize=10.5, color=mute); fig.subplots_adjust(left=.035, right=.985, top=.80, bottom=.15, hspace=.75, wspace=.1); fig.savefig('pictures/design-winners.png', dpi=125)
