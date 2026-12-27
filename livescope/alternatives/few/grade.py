"""Grades exam.py results. Alarm levels from practice scenes (18000s), scores from new ones (19000s). Usage: python grade.py"""
import glob, json, math, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..')); sys.argv = sys.argv[:1]
import finals as F, grade as G
F.SET['lakes'] = dict(r=29.5, sep=.3556, dep=(4., 8.)); O = {}; TS = ('-45', '-55')
for f in sorted(glob.glob('results/exam_*.jsonl')):
    name, st = os.path.basename(f)[5:-6].rsplit('_', 1); R = [json.loads(l) for l in open(f)]; P, E = [o for o in R if o['scene'] < 19000], [o for o in R if o['scene'] >= 19000]; gap = math.degrees(F.SET[st]['sep'] / F.SET[st]['r']); n = len(E)
    if len(P) < 40 or not E: continue
    r = O.setdefault(name, {}).setdefault(st, dict(practice=len(P), exam=n))
    for how in ('simple', 'fit'):
        T = G.level(P, how); al = sorted((c[1] for o in R for k in ('none-45', 'one-45', 'one-55') if (c := G.call(o[k], how))), reverse=True); m = int(.02 * 3 * len(R)); Te = max(3., al[m] + 1e-6) if len(al) > m else 3.; fa = sum(1 for o in E for k in ('none-45', 'one-45', 'one-55') if (c := G.call(o[k], how)) and c[1] >= T); r[how] = dict(false_pct=round(100 * fa / 3 / n, 1))
        for k in ('plain', 'speed', 'pieces', 'three'):
            for ts in TS:
                if k + ts not in E[0]: continue
                w = [bool((c := G.call(o[k + ts], how)) and c[1] >= T and abs(c[0][1] - c[0][0] - gap) < .2 * gap and abs(np.mean(c[0]) - np.mean(o['truth'])) < .45) for o in E]; we = [bool((c := G.call(o[k + ts], how)) and c[1] >= Te and abs(c[0][1] - c[0][0] - gap) < .2 * gap and abs(np.mean(c[0]) - np.mean(o['truth'])) < .45) for o in E]; r[how][k + ts] = dict(right=round(100 * np.mean(w)), likely=G.lik(sum(w), n), equal_alarm=round(100 * np.mean(we)), equal_likely=G.lik(sum(we), n))
                if st == 'lakes': r[how][k + ts]['by_lake'] = {q: round(100 * np.mean([a for a, o in zip(w, E) if o['kind'] == q])) for q in dict.fromkeys(o['kind'] for o in E)}
    for ts in TS:
        e = np.array([abs(o['one' + ts]['peak'][1] - o['side']) for o in E]); r['side_one' + ts] = dict(middle=round(float(np.median(e)), 2), wrong_pct=round(100 * float((e > 3).mean()))); w = []
        for o in E: (a, b), (c, d) = o['sides'], [p[1] for p in o['sides' + ts]]; w.append(max(abs(a - c), abs(b - d)) < 2 or max(abs(a - d), abs(b - c)) < 2)
        r['side_two' + ts] = dict(right=round(100 * np.mean(w)), likely=G.lik(sum(w), n))
        if st == 'lakes':
            z = sorted(20 * math.log10(o['none-45']['spot'][1]) for o in P + E); cut = z[int(.95 * len(z))]; w = [abs(o['one' + ts]['spot'][0] - o['truth'][0]) < .75 and 20 * math.log10(o['one' + ts]['spot'][1]) > cut for o in E]; r['loudest_is_fish' + ts] = round(100 * np.mean(w))
json.dump(O, open('results/exam.json', 'w'), indent=1)
for st in ('far', 'near', 'lakes'):
    print('\n' + st)
    for n, r in sorted(O.items(), key=lambda q: -q[1].get(st, {}).get('fit', {}).get('plain-45', {}).get('right', -1)):
        if st in r: q = r[st]; s = lambda h: '/'.join(str(q[h]['plain' + t]['right']) for t in TS) + f" {q[h]['plain-45']['likely']} false {q[h]['false_pct']}" + ('' if st == 'lakes' else f" speed {q[h]['speed-45']['right']} pieces {q[h]['pieces-45']['right']} three {q[h]['three-45']['right']}"); print(f"{n:26s} n={q['exam']:3d} | plain {s('simple')} | fit {s('fit')} | one fish side off {q['side_one-45']['middle']}/{q['side_one-55']['middle']}, wrong {q['side_one-45']['wrong_pct']}% | two sides {q['side_two-45']['right']}/{q['side_two-55']['right']}% {q['side_two-45']['likely']}" + (f" | loudest is fish {q['loudest_is_fish-45']}/{q['loudest_is_fish-55']}%" if st == 'lakes' else ''))
