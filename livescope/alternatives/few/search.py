"""Beam-math search under a hard limit on receive lines. Every result saved as found. Usage: python search.py <random tries> <refinements>"""
import json, os, sys, time
import numpy as np
import flex as X, core as K
F = 'results/search.jsonl'; TIERS = {16: (2,), 24: (3, 4), 32: (5,), 48: (6, 7, 8)}; FWD = (-20, -10, -5, 46, 52, 58, 64); t0 = time.time()
BASE = {'X': X.judge(X.lvs34()), 'same': X.judge(X.lvs34(), psis=FWD)}


def draw(face, tier, r):
    c = lambda *a: a[r.integers(len(a))]; U = r.uniform; share = c(1, 1, 1, 2); n = c(*TIERS[tier]) * share if not (face == 'same' and r.random() < .3) else max(1, c(*TIERS[tier]) // 2); m = c(*[k for k in range(1, n + 1) if n % k == 0 and k <= 8]); wc = c(2., 3., 3.8, 4.7, 6.); q = dict(face=face, tier=tier, cols=int(m), segs=int(n // m), order=c('blocks', 'shuffled fours', 'each phase shuffled'), block=c(1, 1, 2, 3), seed=int(r.integers(1 << 30)), span=float(U(.4, 1)), wc=wc, defocus=float(c(0., 0., U(.1, .8))), share=int(share))
    if face == 'same': room = float(U(0, 5)) if m > 1 else 0.; e = 21.3 - wc / 2 - room / 2; g = wc + room + .15; b = float(U(max(-e + g, -e * .9), min(e - g, e * .9))) if 2 * g < 2 * e else 0.; w = float(U(.55, 1)); q.update(tilt=22.5, room=room, lanes=[-e * w, b * w, e * w])
    return q


def trial(q):
    try: d = X.build(q)
    except (ValueError, IndexError): return None
    if d.amps > q['tier'] or d.lines > 96: return None
    ok, gap, hit = d.fit()
    if not ok or hit: return None
    j = X.judge(d, dps=.45) if q['face'] == 'X' else X.judge(d, dps=.45, psis=FWD); b = BASE[q['face']]; s, cov = K.points(j, b); s += max(0., 100 * float((b['cover'] >= np.median(b['cover']) - 10).mean()) - cov) / 10 if q['face'] == 'same' else 0.   # a narrower fan is reported, not scored
    o = dict(q=q, score=round(s, 3), coverage=round(cov, 1), gap=gap, receive=d.amps, send=d.sends, **{k: round(v, 3) if isinstance(v, float) else v for k, v in j.items() if k not in ('cover', 'lines', 'pings')}, pings=d.pings); open(F, 'a').write(json.dumps(o) + '\n'); return o


if __name__ == '__main__':
    n1, n2 = int(sys.argv[1]), int(sys.argv[2]); seen = [json.loads(l) for l in open(F)] if os.path.exists(F) else []
    for face in ('X', 'same'):
        for tier in TIERS:
            mine = [o for o in seen if o['q']['face'] == face and o['q']['tier'] == tier]; r = np.random.default_rng(tier * 10 + (face == 'X') + 7000 * len(mine)); k = tries = 0
            while k < n1 + n2 and tries < 30 * (n1 + n2):
                tries += 1; q = draw(face, tier, r)
                if k >= n1 and mine:
                    w, q = q, dict(sorted(mine, key=lambda o: -o['score'])[:6][r.integers(min(6, len(mine)))]['q'])
                    for a in r.choice(['order', 'block', 'seed', 'span', 'wc', 'defocus', 'lanes'], 2, replace=False):
                        if a in q and a in w: q[a] = w[a] if not isinstance(q[a], float) or r.random() < .4 else q[a] + .3 * (w[a] - q[a])
                o = trial(q)
                if o: mine.append(o); k += 1
            t = max(mine, key=lambda o: o['score']); print(f"{(time.time() - t0) / 60:4.1f} min {face:4s} up to {tier}: {k} of {tries}", {a: t[a] for a in ('score', 'receive', 'send', 'updown', 'leftright', 'ghost', 'worst_ghost', 'haze', 'strength', 'coverage')}, {a: t['q'][a] for a in ('cols', 'segs', 'order', 'wc', 'share')}, flush=True)
    print('baselines', {f: {k: round(v, 2) for k, v in b.items() if isinstance(v, float)} for f, b in BASE.items()}, 'DONE')
