"""Does every element, with its backing, sit inside the shell? Checks all 8 corners of every element against the outline less the wall, the width, and the neighbouring strips. Also draws the to-scale section."""
import json, math, sys
import numpy as np


def inside(p, poly):                    # distance to the outline, positive inside
    P = np.array(poly, float); Q = np.roll(P, -1, 0); d = Q - P; t = np.clip(((p[:, None] - P) * d).sum(-1) / (d ** 2).sum(-1), 0, 1); m = np.hypot(*(p[:, None] - (P + t[..., None] * d)).transpose(2, 0, 1)).min(1); c = np.zeros(len(p), bool)
    for (x1, y1), (x2, y2) in zip(P, Q): k = (y1 > p[:, 1]) != (y2 > p[:, 1]); c ^= k & (p[:, 0] < (x2 - x1) * (p[:, 1] - y1) / (y2 - y1 + 1e-12) + x1)
    return np.where(c, m, -m)


def boxes(B):                           # element corners, elements x 8 x 3, from the radiating face back through the backing
    E = B['elements']; pos, ah, al = (np.array([e[k] for e in E], float) for k in ('pos', 'ahead', 'along')); ac = np.cross(al, ah); la, lc, dp = (np.array([e[k] for e in E], float)[:, None] for k in ('size_along', 'size_across', 'depth')); return np.stack([pos + a * al * la / 2 + c * ac * lc / 2 - d * ah * dp for a in (-1, 1) for c in (-1, 1) for d in (0, 1)], 1)


def check(B):
    K = boxes(B); p = K.reshape(-1, 3); w = B['shell_mm'][2] / 2; gap = inside(p[:, 1:], B['outline_yz_mm']); side = w - np.abs(p[:, 0]); lanes = {}
    for e, k in zip(B['elements'], K): q = lanes.setdefault(e['array'], [9e9, -9e9]); q[0] = min(q[0], k[:, 0].min()); q[1] = max(q[1], k[:, 0].max())
    L = sorted(lanes.values()); apart = min(b[0] - a[1] for a, b in zip(L, L[1:])); y, z = np.ptp(p[:, 1]), np.ptp(p[:, 2]); return dict(unit=B['name'], elements=len(K), smallest_gap_to_outline_mm=round(float(gap.min()), 2), smallest_gap_to_sides_mm=round(float(side.min()), 2), smallest_gap_between_strips_mm=round(float(apart), 2), parts_take_up_mm=[round(float(y), 1), round(float(z), 1), round(float(np.ptp(p[:, 0])), 1)], fits=bool(gap.min() >= B['window_mm'] - .01 and side.min() >= B['wall_mm'] and apart > 0))


def best_tilt(B):                       # which tilts could the shell hold at all, strips crossing at their middles?
    o = []
    for t in np.arange(0, 60, .5):
        r = math.radians(t); s = 73.; c = np.array([[y * s * math.cos(r) + b * 8 * math.sin(r), -y * s * math.sin(r) - b * 8 * math.cos(r)] for y in (-1, 1) for b in (0, 1)]); ok = any((inside(c + [dy, dz], B['outline_yz_mm']) >= 1.49).all() for dy in np.arange(-12, 12.1, 2) for dz in np.arange(-60, 0, 1.)); o.append((t, ok))
    return max(t for t, ok in o if ok)


if __name__ == '__main__':
    R = [check(json.load(open(f'builds/{n}.json'))) for n in ('lvs34', 'lvs32')]; B = json.load(open('builds/lvs34.json')); W = B['shell_mm'][2]; R[0]['steepest_tilt_that_still_fits_deg'] = float(best_tilt(B)); R[0]['largest_active_face_mm'] = dict(length=round(B['shell_mm'][0] - 2 * B['wall_mm'], 1), width_each=round(W / 3 - 2 * B['wall_mm'], 1), how='161.7 less two 2.5 mm walls; 47.8 / 3 less two 2.5 mm walls. Walls are a guess'); json.dump(R, open('results/fit_check.json', 'w'), indent=1); print(json.dumps(R, indent=1))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import Polygon, Rectangle
    fig, a = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw=dict(width_ratios=[2.6, 1])); K = boxes(B); C = dict(A='tab:blue', B='tab:green', C='tab:red'); NM = dict(A='far strip, tilted -22.5 deg', B='middle strip, level', C='near strip, tilted +22.5 deg'); s = 'ABC'
    a[0].add_patch(Polygon(B['outline_yz_mm'], fc='#eeeeee', ec='k', lw=2)); a[1].add_patch(Rectangle((-W / 2, -77.5), W, 77.5, fc='#eeeeee', ec='k', lw=2))
    for q in s:
        k = K[[i for i, e in enumerate(B['elements']) if e['array'] == q]]
        for b in k: a[0].add_patch(Polygon(b[[0, 4, 5, 1]][:, 1:], fc=C[q], ec='none', alpha=.55)); 
        a[0].plot([], [], color=C[q], lw=6, alpha=.6, label=NM[q]); y0, y1 = k[..., 2].min(), k[..., 2].max(); x0, x1 = k[..., 0].min(), k[..., 0].max(); a[1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=C[q], alpha=.55)); e = B['elements'][s.index(q) * 156 + 78]; a[0].annotate('', xy=(e['pos'][1] + 32 * e['ahead'][1], e['pos'][2] + 32 * e['ahead'][2]), xytext=e['pos'][1:], arrowprops=dict(arrowstyle='->', color=C[q], lw=2))
    a[0].annotate('', xy=(-80.85, 42), xytext=(80.85, 42), arrowprops=dict(arrowstyle='<->')); a[0].text(0, 44, '161.7 mm', ha='center', va='top'); a[0].annotate('', xy=(88, 0), xytext=(88, -77.5), arrowprops=dict(arrowstyle='<->')); a[0].text(90, -39, '77.5 mm', rotation=90, va='center'); a[1].annotate('', xy=(-W / 2, 8), xytext=(W / 2, 8), arrowprops=dict(arrowstyle='<->')); a[1].text(0, 10, '47.8 mm', ha='center', va='top'); a[0].text(-73, 3, 'each strip: 156 elements, 146 mm long, 0.936 mm apart', va='top')
    for x, t in zip(a, ('From the side, down position. Shell outline traced from Garmin\'s drawing', 'From the end')): x.set_aspect('equal'); x.set_title(t, fontsize=10); x.set(xlabel='mm', ylabel='mm')
    a[0].set_xlim(-95, 98); a[0].set_ylim(50, -84); a[1].set_xlim(-32, 32); a[1].set_ylim(50, -84); a[0].legend(loc='lower left', fontsize=9); plt.suptitle('LVS34 model, to scale. Strip depth (8 mm with backing), walls and strip width are not published'); plt.tight_layout(); plt.savefig('lvs34_section.png', dpi=100)
