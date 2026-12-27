"""Rescore realworld.py's saved errors by distance: 3 m to 15 m (50 ft, the new target) against 15 to 26 m (85 ft, the old one). Usage: python byrange.py [rows file]"""
import collections, json, sys, torch
RC = torch.arange(3., 26., .15)[::2]; X = collections.defaultdict(list)
for q in open(sys.argv[1] if len(sys.argv) > 1 else 'results/realworld_rows.jsonl'):
    r = json.loads(q)
    for k, e in r['err']: X[tuple(k), r['id'][2]].append(torch.tensor(e).abs() * 100)
n = len(next(iter(X.values()))); print(n, 'lakes each. Typical/worst 5% cm and misses over 50 cm: to 50 ft | 50 to 85 ft')
for (k, m), v in X.items():
    e = torch.stack(v); assert e.shape[1] == len(RC); f = lambda j: f"{e[:, j].median():4.0f}/{torch.quantile(e[:, j].flatten(), .95):4.0f} {(e[:, j] > 50).float().mean() * 100:5.1f}%"
    print(f"{'rough ' if m else 'normal'} {k[0]:46s} {k[1]:12s} {f(RC <= 15.24)} | {f(RC > 15.24)}")
