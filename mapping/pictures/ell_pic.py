"""Row, column, L and block drawn to scale with ell.py's results at 49 ft. Run from mapping/: python pictures/ell_pic.py"""
import json, re
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sq = {'row, side by side': [(2 * i, 5) for i in range(6)], 'column, up and down': [(5, 2 * i) for i in range(6)], 'L, spread out': [(0, 10), (2, 10), (6, 10), (10, 10), (0, 6), (0, 0)], 'block, 3 wide 2 tall': [(x, y) for x in (0, 5, 10) for y in (0, 10)]}; T = ['Row', 'Column', 'Spread-out L', 'Block']
log = open('results/ell.log').read().split('== 49 ft')[1]; num = lambda k: [float(v) for v in re.findall(r'[\d.]+', next(l for l in log.splitlines() if l.startswith(k))[len(k):])]; g = num('just guessing')
inch = lambda f: f'{f:.1f} ft' if f >= .95 else f'{round(f * 12)} in'
plt.rcParams['font.family'] = ['Avenir Next', 'DejaVu Sans']; ink, mute = '#1c2b3a', '#5a6a7a'; fig, ax = plt.subplots(1, 4, figsize=(13.5, 6), facecolor='white')
for a, (k, P), t in zip(ax, sq.items(), T):
    f, *_, dz, dx = num(k); a.add_patch(Rectangle((0, 0), 48, 48, fc='#f1f4f7', ec='#c9d2db', lw=1)); [a.add_patch(Rectangle((x * 4 + .4, y * 4 + .4), 7.2, 7.2, fc='#2a6fbb', ec='none')) for x, y in P]; a.set_xlim(-1, 60); a.set_ylim(88, -1); a.set_aspect('equal'); a.axis('off'); a.set_title(t, fontsize=16, weight='bold', color=ink, loc='left', pad=8)
    a.text(0, 57, f'{f:.0f}% found', fontsize=17, weight='bold', color=ink, va='center')
    for y, n, v, gs in ((67, 'Depth', dz, g[0]), (76, 'Left or right', dx, g[1])): bad = v > .5 * gs; a.text(0, y, f'{n}: ' + ('just guessing' if bad else f'within about {inch(v)}'), fontsize=12.5, color='#a33a2c' if bad else '#1d6b45', weight='medium', va='center')
fig.suptitle('Six squares, four ways to arrange them', x=.04, y=.975, ha='left', fontsize=20, weight='bold', color=ink); fig.text(.04, .875, 'Fish 12 inches and up, 49 ft away. Drawn to scale: each square is 8 mm, the face is 48 mm (about 2 inches).', fontsize=12, color=mute); fig.text(.04, .03, 'Simulated. 48 lakes, three angles each, so give or take about 5 points. Errors are the middle value for fish it found. One swimming fish near the bottom, boat drifting slowly and its path known.', fontsize=10, color=mute); fig.subplots_adjust(left=.04, right=.99, top=.78, bottom=.06, wspace=.08); fig.savefig('pictures/row-vs-L.png', dpi=125)
