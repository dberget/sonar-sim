"""Writes piece tables (mm, degrees) for the two baselines and any chosen search results. Usage: python save_tables.py baselines | python save_tables.py <label> <line number in results/search.jsonl>"""
import json, sys, core as K, families as M
def save(d, label, extra=None): ok, gap, hit = d.fit(); assert ok and not hit; json.dump(dict(name=d.name, use=d.use, lines=d.lines, pings_per_picture=d.pings, piece_depth_mm=d.depth, shell_gap_mm=gap, frame='x across the fan, y along the fan toward the bow, z out of the window toward the water, all mm; tilt turns a piece toward +y, side turns it toward +x, degrees; height is along the strip, width across it', **(extra or {}), pieces=d.table()), open(f'pieces/{label}.json', 'w'), indent=0); print(label, d.name, 'lines', d.lines, 'gap', gap)
if __name__ == '__main__':
    if sys.argv[1] == 'baselines': save(K.lvs34(), 'lvs34_wired'); save(K.lvs34(False), 'lvs34_separate')
    else: o = json.loads(open('results/search.jsonl').read().splitlines()[int(sys.argv[2])]); save(M.make(o['family'], o['q']), sys.argv[1], dict(made_from=o['q'], search_score=o['score']))
