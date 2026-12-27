"""Normal picture beside the Brush X-ray, from xray.py's saved piles. Run from mapping/: python pictures/xray_pic.py <seed> <boat> <place>"""
import math, sys, torch
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
seed, boat, place = int(sys.argv[1]), sys.argv[2], sys.argv[3]; r = torch.load(f'results/xray_{seed}.pt'); I = r['imgs'][f'{boat} | {place}']; FT = 3.28084
COP = LinearSegmentedColormap.from_list('c', ['#020202', '#2a0f02', '#7a3410', '#cf6a28', '#ffc65a', '#fff6cf']); q0, e0 = I['q'][:, 0].numpy(), I['e'][0].numpy(); yy = np.linspace((r['F'][1] - 2.2) * FT, (r['F'][1] + 2.2) * FT, 520); zz = np.linspace(5.5, 14.2, 300); Yg, Zg = np.meshgrid(yy / FT + .04, zz / FT - .57); R = np.hypot(Yg, Zg); E = np.degrees(np.arctan2(Zg, Yg))
def warp(m): fi = np.clip((R - q0[0]) / (q0[1] - q0[0]), 0, len(q0) - 2); fj = np.clip((E - e0[0]) / (e0[1] - e0[0]), 0, len(e0) - 2); i, j = fi.astype(int), fj.astype(int); a, b = fi - i, fj - j; m = m.numpy(); return np.where((R > q0[0]) & (R < q0[-1]) & (E > e0[0]) & (E < e0[-1]), (1 - a) * (1 - b) * m[i, j] + a * (1 - b) * m[i + 1, j] + (1 - a) * b * m[i, j + 1] + a * b * m[i + 1, j + 1], 1e-12)
db = lambda m: 10 * np.log10(m + 1e-12); plt.rcParams['font.family'] = ['Avenir Next', 'DejaVu Sans']; fig, ax = plt.subplots(3, 2, figsize=(13.5, 12.6), facecolor='#0d141c'); top = db(I['still'][0].max().item()); cut = db(I['xray'][0].max().item())
for row, (v, t) in zip(ax, enumerate(('No fish', f'{r["L"] * 39.4:.0f}-inch bass, hovering', f'{r["L"] * 39.4:.0f}-inch bass, cruising'))):
    n = np.clip((db(warp(I['still'][v])) - top + 38) / 38, 0, 1); x = np.clip((db(warp(I['xray'][v])) - cut) / 8, 0, 1); gray = np.stack([n * .42] * 3, -1) * np.array([.75, .9, 1.]); glow = gray * (1 - x[..., None]) + x[..., None] * np.array([.25, 1., .55])
    for a, im, nm in ((row[0], COP(n), 'Normal picture'), (row[1], glow, 'Brush X-ray')):
        a.imshow(im, extent=(yy[0], yy[-1], zz[-1], zz[0]), aspect='auto'); a.set_title(f'{nm}: {t}', color='white', fontsize=13.5, weight='bold', loc='left'); a.tick_params(colors='#c8d2dc'); a.set_ylabel('depth, ft', color='#c8d2dc')
        if v: a.add_patch(matplotlib.patches.Ellipse((r['F'][1] * FT, r['F'][2] * FT), 1.9, 1.9, fill=False, ec='#39e0ff', lw=1.6, ls='--'))
[a.set_xlabel('feet ahead of the boat', color='#c8d2dc') for a in ax[-1]]; fig.text(.055, .008, f'Simulated. {place.capitalize()}, boat: {boat}. Blue ring: where the bass really is. Right side: the still scene in gray, anything moving in green. Two seconds of pings.', color='#9fb0bf', fontsize=11); fig.subplots_adjust(left=.055, right=.985, top=.965, bottom=.065, hspace=.24, wspace=.13); fig.savefig(sys.argv[4], dpi=100)
for k, o in r['out'].items(): print(f"{k:46s} normal hit {o['normal']['hit'][1:]} | xray: empty peak {o['xray']['peak'][0]:.2f}, at bass {[round(v, 2) for v in o['xray']['near'][1:]]}, hit {o['xray']['hit'][1:]}")
