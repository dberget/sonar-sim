"""Follow-up to bounds.py: check the math against Garmin's published separation, tune the sunflower, then take pieces away. Writes results/results_bounds2.json and pictures/bounds.png."""
import json, math, random, time
import torch, bounds as B
t0 = time.time(); O = {}; n1 = lambda r: f"{r['straight']['updown']:.2f} up-down, {r['straight']['leftright']:.1f} left-right, ghost {max(r['straight']['ghost_db'], r['45 off']['ghost_db']):.0f} dB, haze {max(r['straight']['haze_db'], r['45 off']['haze_db']):.0f} dB"
print('Check, nothing adjusted. Half-loudness width straight ahead, as inches at 100 ft, beside Garmin\'s published separation:')
for k, n, pub in (('LVS34, 3 x 156', 156, 14), ('LVS32, 3 x 96 at the same spacing', 96, 22)):
    L = n * B.P; w = [B.width(torch.cat([B.line(n, L) for _ in range(3)]).float(), B.BIG, math.radians(a), False) for a in (0, 30)]; O[k] = [v * math.pi / 180 * 1200 for v in w]; print(f'  {k}: {O[k][0]:.1f} in straight ahead, {O[k][1]:.1f} in at 30 degrees off | published {pub} in', flush=True)
def flower(n, w, h, ga, p): k = (torch.arange(n) + .5) / n; i = torch.arange(n) + .5; r = k ** p; t = i * ga; return torch.stack([r * torch.cos(t) * w / 2, r * torch.sin(t) * h / 2], 1)
def clash(p, s): d = (p[:, None] - p[None]).abs(); return bool((((d[..., 0] < s[0] * .999) & (d[..., 1] < s[1] * .999)).sum() > len(p)))
SZ = {'0.94 mm square': (B.P, B.P), '2 mm wide, 0.94 tall': (.002, B.P), '4.7 mm wide, 0.94 tall': B.BIG}; cost = lambda r: max(0., 20 + max(q['ghost_db'] for q in r.values())) * .12 + math.log2(r['straight']['updown'] / .63) * 1.2 + math.log2(r['straight']['leftright'] / 1.6)   # wants sharp both ways and ghosts under -20 dB
r = random.Random(3); pool = []
def trial(q):
    s = SZ[q['size']]; p = flower(468, B.W - s[0], B.H - s[1], q['ga'], q['p'])
    if clash(p, s): return
    j = B.judge(p.float(), s); pool.append((cost(j), q, j))
trial(dict(size='0.94 mm square', ga=2.39996, p=.5)); [trial(dict(size=r.choice(list(SZ)), ga=r.choice((2.39996, 2.39996, r.uniform(1.8, 2.9))), p=r.uniform(.33, .75))) for _ in range(70)]; pool.sort(key=lambda q: q[0])
for _ in range(50): q = dict(r.choice(pool[:6])[1]); q['ga'] += r.gauss(0, .004); q['p'] = min(.9, max(.3, q['p'] + r.gauss(0, .04))); trial(q); pool.sort(key=lambda q: q[0])
best = pool[0]; print(f'\nTuned {len(pool)} sunflowers that physically fit. Best: {best[1]} -> {n1(best[2])}'); [print('   next:', q[1], n1(q[2])) for q in pool[1:4]]; O['best'] = best[1:]; S = SZ[best[1]['size']]; print('\nTaking pieces away, same face:')
fl = lambda n: flower(n, B.W - S[0], B.H - S[1], best[1]['ga'], best[1]['p']).float(); N = (468, 312, 234, 156, 96, 48); O['fewer'] = {}
for n in N: a, b = B.judge(fl(n), S), B.judge(torch.cat([B.line(n // 3, B.H, t) for t in (8, 0, -8)]).float(), (.0047, B.H / (n // 3))); O['fewer'][n] = (a, b); print(f'  {n:3d} pieces: sunflower {n1(a)}   |   X {n1(b)}', flush=True)
json.dump(O, open('results/results_bounds2.json', 'w'), indent=1)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams['font.family'] = ['Avenir Next', 'DejaVu Sans']; ink, mute = '#1c2b3a', '#5a6a7a'; gx = torch.cat([B.line(156, B.H, t) for t in (8, 0, -8)]).float(); fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.2), facecolor='white', gridspec_kw=dict(width_ratios=(1, 1.25)))
A = torch.arange(-12, 12.01, .1); E = torch.arange(-20, 20.01, .1); aa, ee = torch.meshgrid(torch.deg2rad(A), torch.deg2rad(E), indexing='ij')
for row, (t, p, s) in zip(ax, (("Garmin's X", gx, B.BIG), ('Tuned sunflower', fl(468), S))):
    a = row[0]; a.add_patch(Rectangle((-77.5 / 2, -81), 77.5, 162, fc='#f1f4f7', ec='#c9d2db')); [a.add_patch(Rectangle((x * 1e3 - s[0] * 500, y * 1e3 - s[1] * 500), s[0] * 1e3, s[1] * 1e3, fc='#2a6fbb', ec='none')) for x, y in p.tolist()]; a.set_xlim(-62, 62); a.set_ylim(-84, 84); a.set_aspect('equal'); a.axis('off'); a.set_title(t, fontsize=17, weight='bold', color=ink, loc='left'); j = B.judge(p, s); a.text(-62, -80, '', fontsize=1)
    v = B.view(p, s, aa.reshape(-1), ee.reshape(-1), 0., 0.); v = 20 * torch.log10(v / v.max()).reshape(aa.shape); b = row[1]; im = b.imshow(v.T, extent=(-12, 12, -20, 20), origin='lower', aspect='auto', cmap='Blues_r', vmin=-40, vmax=0); b.set_title(f"One fish looks like this: {j['straight']['updown']:.1f}° tall, {j['straight']['leftright']:.1f}° wide", fontsize=13, color=ink, loc='left'); b.set_xlabel('Degrees left or right', color=mute); b.set_ylabel('Degrees up or down', color=mute); b.tick_params(colors=mute); fig.colorbar(im, ax=b, label='dB below the real fish', pad=.02)
fig.suptitle('Same 468 pieces, same shell, arranged two ways', x=.04, y=.98, ha='left', fontsize=20, weight='bold', color=ink); fig.text(.04, .015, 'Calculated beam patterns, not lake tests. Gray box: the LVS34 shell, 162 x 77.5 mm. Garmin\'s X angle is assumed. Both assume every piece is heard separately.', fontsize=10.5, color=mute); fig.subplots_adjust(left=.04, right=.97, top=.89, bottom=.09, hspace=.28, wspace=.1); fig.savefig('pictures/bounds.png', dpi=120); print(f'\n{time.time() - t0:.0f} s')
