"""Same six 8 mm squares, arranged as a row, a column, an L, a T or a block. Which finds fish, and which can tell how deep and how far left or right? Fish 12 inches and up, 33 and 50 ft out, 0, 4 and 8 degrees off center.
Uses design.py's tile recordings (48 x 48 mm face, aimed 10 degrees down, one 8 mm sender, boat drifting 1 cm a second, path known to .03 mm, movement as the clue, sound at 390, 450 and 510 kHz).
The whole picture is searched: distance, angle and depth. 'Found' = loudest mover beats 95% of empty lakes AND is at the right distance. Position is then read off at that distance, as an average weighted by loudness,
so a layout that cannot sense a direction falls back to the middle of the picture, which is the 'just guessing' line. Usage: FACE=12x12 python ell.py <lakes>"""
import inspect, json, math, os, sys, time
os.environ.setdefault('FACE', '12x12')
import torch, design as G
from hdr import D
G.SND = {'8 mm wide': .008}; G.AZ = (0., 4., 8.); _pick = G.fish3d.pick
def big(u):
    while True:
        k, L = _pick(u)
        if L >= .305: return k, L
G.fish3d.pick = big; AA, ZZ = torch.arange(-12, 12.1, 1., dtype=D), torch.arange(2.2, 3.91, .17, dtype=D)
def points(YB):  # steps in true distance, so every depth and angle is compared at the same moment
    q, a, z = torch.meshgrid(torch.arange(YB - .95, YB + 1.6, .02, dtype=D), AA, ZZ, indexing='ij'); s = q.shape; q, a, z = (v.reshape(-1) for v in (q, a, z)); d = (q ** 2 - (z - G.OZ) ** 2).sqrt() + G.OY; r = torch.deg2rad(a); p = torch.stack([d * torch.sin(r), d * torch.cos(r), z], 1); return p, a, (p - torch.tensor([0., G.OY, G.OZ], dtype=D)).norm(dim=1), s
G.points = points; src = inspect.getsource(G.grade); cut = src.index('out = [q[0].max().item()]'); exec(src[:cut].replace('def grade', 'def picture') + 'return q\n', G.__dict__)   # design.py's own picture maker, stopped before it grades
sq = lambda *P: (0, tuple((x, y, 2, 2) for x, y in P)); LAY = {'row, side by side': sq(*((2 * i, 5) for i in range(6))), 'column, up and down': sq(*((5, 2 * i) for i in range(6))), 'L, squares touching': sq((0, 10), (2, 10), (4, 10), (6, 10), (0, 8), (0, 6)), 'L, spread out': sq((0, 10), (2, 10), (6, 10), (10, 10), (0, 6), (0, 0)), 'T, spread out': sq((0, 0), (3, 0), (7, 0), (10, 0), (5, 4), (5, 10)), 'block, 3 wide 2 tall': sq(*((x, y) for x in (0, 5, 10) for y in (0, 10))), 'L with 8 squares': sq((0, 10), (2, 10), (4, 10), (7, 10), (10, 10), (0, 7), (0, 3), (0, 0))}
def read(q, l):  # -> loudness, distance, angle, depth of the loudest mover
    s = l['s']; m = q.reshape(s); i = int(q.argmax()); d = i // (s[1] * s[2]); r0 = l['r'][i]; w = (m[max(0, d - 1):d + 2].mean(0) / q[i]).reshape(-1).double() ** 6; w = w / w.sum(); n = s[1] * s[2]; a, z = l['a'][:n], l['p'][:n, 2]; return [q[i].item(), r0.item(), (w * a).sum().item(), (w * z).sum().item()]
if __name__ == '__main__':
    n = int(sys.argv[1]); torch.set_grad_enabled(False); assert all(G.valid(d) for d in LAY.values()), [k for k, d in LAY.items() if not G.valid(d)]; os.makedirs('results', exist_ok=True); log = 'results/ell_rows.jsonl'; R = [json.loads(q) for q in open(log)] if os.path.exists(log) else []; had = {r['seed'] for r in R}; t0 = time.time(); keep = open(log, 'a')
    for s in range(40000, 40000 + n):
        if s in had: continue
        l = G.ready(G.lake(s)); out = {k: [read(v, l) for v in G.picture(d, l)] for k, d in LAY.items()}; z = None
        g = torch.Generator().manual_seed(s); u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=D).item(); torch.rand(90000, generator=g, dtype=D); torch.rand(90000, generator=g, dtype=D); torch.randn(90000, generator=g, dtype=D); torch.randn(90000, generator=g, dtype=D); G.R.path(G.R.BOAT['slow drift, 1 cm/s'], g); sg = 1. if u(-1, 1) > 0 else -1.; d0, z0 = l['YB'] + u(-1., 1.), 4 - u(.15, 1.5); assert abs(math.hypot(d0, z0 - G.OZ) - l['R0']) < 1e-9 and sg == l['sg']   # replay lake()'s dice to get the fish's true depth
        r = dict(seed=s, YB=l['YB'], R0=l['R0'], z0=z0, d0=d0, sg=sg, L=l['L'], out=out); R.append(r); keep.write(json.dumps(r) + '\n'); keep.flush()
        if len(R) in (1, 5) or len(R) % 10 == 0: print(len(R), 'of', n, f'{time.time() - t0:.0f} s', flush=True)
    FT = 3.28084; O = {}; med = lambda v: sorted(v)[len(v) // 2] if v else float('nan')
    for YB in (10., 15.):
        V = [r for r in R if r['YB'] == YB]; tr = lambda r, a: (r['sg'] * a, r['z0']); gz = med([abs(r['z0'] - ZZ.mean().item()) * FT for r in V]); gx = med([abs(r['d0'] * math.sin(math.radians(a))) * FT for r in V for a in G.AZ])
        print(f'\n== {YB * FT:.0f} ft, {len(V)} lakes x 3 angles, fish 12 inches and up\n{"":24s} found | 0, 4, 8 deg off | depth off by | left-right off by')
        for k in LAY:
            t = sorted(r['out'][k][0][0] for r in V)[int(.95 * len(V))]; ok = [(r, a, r['out'][k][1 + i]) for r in V for i, a in enumerate(G.AZ) if r['out'][k][1 + i][0] > t and abs(r['out'][k][1 + i][1] - r['R0']) < .25]; by = [100 * sum(q[1] == a for q in ok) / len(V) for a in G.AZ]; dz = [abs(o[3] - r['z0']) * FT for r, a, o in ok]; dx = [abs(r['d0'] * (math.sin(math.radians(o[2])) - math.sin(math.radians(a * r['sg'])))) * FT for r, a, o in ok]
            O[f'{YB:.0f} m | {k}'] = dict(found=sum(by) / 3, by=by, depth_ft=med(dz), side_ft=med(dx)); print(f'{k:24s} {sum(by) / 3:4.0f}% | ' + ' '.join(f'{b:3.0f}%' for b in by) + f'  | {med(dz):4.1f} ft      | {med(dx):4.1f} ft')
        O[f'{YB:.0f} m | just guessing'] = dict(depth_ft=gz, side_ft=gx); print(f'{"just guessing":24s}                         | {gz:4.1f} ft      | {gx:4.1f} ft')
    json.dump(O, open('results/results_ell.json', 'w'), indent=1); print('DONE')
