"""Finalists by the locked rule (best of each family by the full score, then the best three families), plus extras that were not chosen by score and are marked so."""
import json, core as K, families as M
from save_tables import save
R = [json.loads(l) for l in open('results/full.jsonl')]; best = {}
for o in R:
    if o['family'] not in best or o['score'] > best[o['family']]['score']: best[o['family']] = o
order = sorted(best.values(), key=lambda o: -o['score']); json.dump([{k: v for k, v in o.items()} for o in order], open('results/ranking.json', 'w'), indent=1)
for o, n in zip(order[:3], ('final1', 'final2', 'final3')): save(M.make(o['family'], o['q']), n + '_' + o['family'].replace(' ', '_').replace(',', ''), dict(made_from=o['q'], search_score=o['score'], chosen_by='locked score'))
h = max((o for o in json.load(open('results/hybrid.json')) if o['lines'] == 36), key=lambda o: o['score']); save(M.make(h['family'], h['q']), 'extra_zigzag36', dict(made_from=h['q'], search_score=h['score'], chosen_by='extra: best 36-line design that can tell left from right'))
e = best['uneven strips edge']; save(M.make(e['family'], e['q']), 'extra_uneven_strips', dict(made_from=e['q'], search_score=e['score'], chosen_by='extra: best design made of straight strips with the LVS34 mount'))
