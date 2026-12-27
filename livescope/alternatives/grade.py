"""Grades the echo tests by SCORING.md. Alarm levels come from practice scenes (8000s), scores from new ones (9000s). Usage: python grade.py"""
import glob, json, math, os, sys
import numpy as np
from finals import SET
TOL, MID = .2, .45; CASES = ('plain', 'speed', 'pieces', 'three'); rd = lambda f: [json.loads(l) for l in open(f)]
lik = lambda k, n: (lambda p, z: (round(100 * max(0, (p + z * z / 2 / n - z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (1 + z * z / n))), round(100 * min(1, (p + z * z / 2 / n + z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (1 + z * z / n)))))(k / n, 1.96)     # likely range of a share, 95%
def call(o, how):                       # (pair, strength of the claim) or None
    if how == 'simple': a = o['simple']; return None if a is None else (a[:2], 20 * math.log10(a[3] / o['median']))
    a = o['fit']; second = 20 * math.log10(max(o['peak'][2], 1e-9) / o['median']) + a[3]; return None if a[3] < -10 or second < 6 else (a[:2], a[2])
def level(R, how): s = sorted((c[1] for o in R for k in ('none-45', 'one-45', 'one-55') if (c := call(o[k], how))), reverse=True); n = 3 * len(R); m = int(.02 * n); return max(3., s[m] + 1e-6 if len(s) > m else 3.)
if __name__ == '__main__':
    O = {}
    for f in sorted(glob.glob('results/finals_*.jsonl')):
        name, st = os.path.basename(f)[7:-6].rsplit('_', 1); R = rd(f); P, E = [o for o in R if o['scene'] < 9000], [o for o in R if o['scene'] >= 9000]; gap = math.degrees(SET[st]['sep'] / SET[st]['r'])
        if len(P) < 40 or not E: continue
        r = O.setdefault(name, {}).setdefault(st, dict(practice=len(P), exam=len(E)))
        for how in ('simple', 'fit'):
            T = level(P, how); r[how] = dict(alarm_level=round(T, 2)); fa = sum(1 for o in E for k in ('none-45', 'one-45', 'one-55') if (c := call(o[k], how)) and c[1] >= T); r[how]['false_pairs_pct'] = round(100 * fa / 3 / len(E), 1)
            for k in CASES:
                for ts in ('-45', '-55'):
                    ok = sp = 0
                    for o in E:
                        c = call(o[k + ts], how)
                        if c and c[1] >= T: s = abs(c[0][1] - c[0][0] - gap) < TOL * gap; sp += s; ok += s and abs(np.mean(c[0]) - np.mean(o['truth'])) < MID
                    r[how][k + ts] = dict(right=round(100 * ok / len(E)), likely=lik(ok, len(E)), spacing_right=round(100 * sp / len(E)))
        one = np.array([[o[f'one{t}']['peak'][1] - o['side'] for o in E] for t in ('-45', '-55')]); up = np.array([[o[f'one{t}']['peak'][0] - o['truth'][0] for o in E] for t in ('-45', '-55')]); r['side_error_deg'] = [round(float(np.median(np.abs(v))), 2) for v in one]; r['updown_error_deg'] = [round(float(np.median(np.abs(v))), 2) for v in up]
        r['fish_over_background_dB'] = [round(float(np.median([20 * math.log10(o[f'one{t}']['peak'][2] / o['none-45']['median']) for o in E])), 1) for t in ('-45', '-55')]; r['empty_water_loudest_over_background_dB'] = round(float(np.median([20 * math.log10(o['none-45']['peak'][2] / o['none-45']['median']) for o in E])), 1)
    json.dump(O, open('results/finals.json', 'w'), indent=1)
    for st in ('far', 'near'):
        print('\n' + st, '| share of pairs read right, -45 / -55 dB (likely range at -45)')
        for n, r in sorted(O.items(), key=lambda q: -(q[1].get(st, {}).get('fit', {}).get('plain-45', {}).get('right', -1))):
            if st in r: q = r[st]; print(f"{n:34s} n={q['exam']:3d}", *[f"| {h}: " + ' '.join(f"{k} {q[h][k + '-45']['right']}/{q[h][k + '-55']['right']}" + (f" {q[h][k + '-45']['likely']}" if k == 'plain' else f"[{q[h][k + '-45']['spacing_right']}]" if k == 'speed' else '') for k in CASES) + f" false {q[h]['false_pairs_pct']}%" for h in ('simple', 'fit')], f"| side off {q['side_error_deg']} up-down off {q['updown_error_deg']} | fish over background {q['fish_over_background_dB']}")
