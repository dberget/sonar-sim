"""Writes lvs34.pipe, a Bob (github.com/bndrwe/bob) scene of the LVS34 model, from ../builds/lvs34.json.
Every strip sits where the simulator puts it: this checks all 468 element centres against the table before writing.
Scene axes: x = length, y = across, z = up; 1 unit = 100 mm. Beam order, beam length and colours are only for show."""
import json, math, os
H = os.path.dirname(os.path.abspath(__file__)); B = json.load(open(f'{H}/../builds/lvs34.json')); K = .01
to = lambda p: (p[1] * K, p[0] * K, -p[2] * K)                 # table frame (across, length, down) -> scene


def inset(P, walls):                                           # move each edge of a counterclockwise outline inward by its own wall
    n = len(P); L = []
    for i in range(n):
        (x0, y0), (x1, y1) = P[i], P[(i + 1) % n]; d = math.hypot(x1 - x0, y1 - y0); nx, ny = -(y1 - y0) / d, (x1 - x0) / d; L.append((nx, ny, nx * x0 + ny * y0 + walls[i]))
    out = []
    for i in range(n):
        a, b, c = L[i - 1]; d, e, f = L[i]; q = a * e - b * d; out.append((round((c * e - b * f) / q, 5), round((a * f - c * d) / q, 5)))
    return out


P = [(y * K, -z * K) for y, z in B['outline_yz_mm']]
if sum(P[i - 1][0] * P[i][1] - P[i][0] * P[i - 1][1] for i in range(len(P))) < 0: P = P[::-1]
walls = [(B['window_mm'] if abs(P[i][1]) + abs(P[(i + 1) % len(P)][1]) < 1e-6 else B['wall_mm']) * K for i in range(len(P))]
C, W = inset(P, walls), B['shell_mm'][2] * K / 2; pts = lambda Q: '[' + ', '.join(f'({x:.5f},{y:.5f})' for x, y in Q) + ']'
COL = dict(A=(.02, .15, .55), B=(.03, .33, .10), C=(.62, .10, .02)); FIRE = dict(A=9.7, B=10.4, C=11.1); out = []
for a in 'ABC':
    E = [e for e in B['elements'] if e['array'] == a]; n = len(E); mid = [sum(to(e['pos'])[k] for e in E) / n for k in range(3)]; al = to(E[0]['along']); tilt = math.degrees(math.atan2(al[2], al[0])); p = math.dist(to(E[0]['pos']), to(E[-1]['pos'])) / (n - 1); e = E[0]
    for i, q in enumerate(E): s = (i - (n - 1) / 2) * p; assert math.dist(to(q['pos']), (mid[0] + s * math.cos(math.radians(tilt)), mid[1], mid[2] + s * math.sin(math.radians(tilt)))) < 2e-5
    side = dict(A=-1, B=0, C=1)[a]; c = COL[a]; print(a, n, 'elements match, tilt', round(tilt, 2), 'middle', [round(v, 4) for v in mid])
    out.append(f"""strip{a} = box({e['size_along']*K:.6f}, {e['size_across']*K:.4f}, {e['depth']*K:.4f}, z0=0, at=[((i-{(n-1)/2})*{p:.7f},0,0) for i in range({n})])
  | rot(0,{-tilt:.4f},0) | move({mid[0]:.5f},{mid[1]:.5f}+{side}*spread,{mid[2]:.5f}) | rot(0,0,spin)
  | mat("plain{a}", color={c}, roughness=0.42, emissive={c}, emission=1.6*fire{a})""")
    for j, s in enumerate((-1, 1)):                            # two 22.5 degree slices, 22.5 to 45 degrees either side of straight ahead
        lo = tilt + s * 22.5; hi = tilt + s * 45
        out.append(f"""beam{a}{j} = extrude2d([({mid[0]:.5f},{mid[2]:.5f})] + [({mid[0]:.5f}+len{a}*sin(radians({lo:.4f}+{hi-lo:.4f}*k/12)), {mid[2]:.5f}-len{a}*cos(radians({lo:.4f}+{hi-lo:.4f}*k/12))) for k in {'range(13)' if s > 0 else 'range(12,-1,-1)'}], -0.012, 0.012)
  | rot(90,0,0) | move(0,{mid[1]:.5f},0 if fire{a} > 0 else 60) | rot(0,0,spin) | mat("glow{a}", color={c}, alpha=0.34, roughness=1, emissive={c}, emission=1.6)""")
for s, nm in ((-1, 'shellL'), (1, 'shellR')):
    z = lambda w: (-w, 0) if s > 0 else (0, w)                 # rot(90,0,0) sends extrusion height z to -y
    a, b = z(W); c, d = z(W - B['wall_mm'] * K); c, d = (c, .01) if s > 0 else (-.01, d)
    out.append(f"""{nm} = extrude2d({pts(P)}, {a:.4f}, {b:.4f}) | bevel(vertical, 0.025, segs=5)
  | cut(extrude2d({pts(C)}, {c:.4f}, {d:.4f})) | rot(90,0,0) | move(0,{s}*part,lift) | rot(0,0,spin)
  | mat("shellplastic", color=(0.012,0.013,0.015), roughness=0.58)""")
body = '\n'.join(out)
head = f"""# Written by make_scene.py from ../builds/lvs34.json. Do not edit by hand.
def go(a, b) = ease(clamp((t-a)/(b-a),0,1))
_u = clamp(t-5.2, 0, 2)
spin = -28 + 90*min(t,5.2) + 90*(_u - _u*_u/4) + 3*max(t-7.2,0) + 360*go(12.3,15.7)
part = 0.45*go(2.8,3.7)
lift = 2.6*go(3.4,4.8)
spread = 0.34*(go(4.7,5.7) - go(8.6,9.5))
""" + '\n'.join(f'fire{a} = go({FIRE[a]},{FIRE[a]+.25})\nlen{a} = 0.004 + 1.75*go({FIRE[a]},{FIRE[a]+.6})' for a in 'ABC') + '\n'
tail = """
world(top=(0.012,0.022,0.034), horizon=(0.02,0.036,0.052), bottom=(0.006,0.012,0.02), strength=1)
light("area", at=(-2.6,-3.4,3.2), look=(0,0,0.35), power=170, size=1.6, color=(1,0.96,0.9))
light("area", at=(3.2,2.4,2.4), look=(0,0,0.4), power=420, size=1.2, color=(0.7,0.86,1))
light("area", at=(-3.4,2.2,1.0), look=(0,0,0.4), power=260, size=1.0, color=(0.6,0.85,1))
light("area", at=(2.6,-4.2,3.0), look=(0,0,0.3), power=150, size=2.2)
_m = go(6.1,7.3) - go(8.3,9.4)
_b = go(8.3,9.6)
def mix(a, b, c) = lerp(lerp(a, c, _b), b, _m)
camera((mix(0,0.12,0), -mix(3.1,1.2,5.4), mix(1.15,0.02,0.35)), (mix(0,0.3,0), -mix(0,0.49,0), mix(0.36,0.2,-0.32)), fov=32)
"""
txt = head + body + tail + 'render(size=(1920,1080), spp=48, frames=480, fps=30, ground=false, bounces=5)\n'
open(f'{H}/lvs34.pipe', 'w').write(txt)
