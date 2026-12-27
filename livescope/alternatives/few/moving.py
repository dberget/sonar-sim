"""The switched design hears its groups on different pings. Here everything shifts by a random fraction of a wave between those pings, as a gliding fish or drifting boat would do. Same scenes as exam.py. Usage: python moving.py <piece table> far|lakes <first> <scenes>"""
import math, os, sys
import numpy as np, torch
import exam as E, flex as X
path, st, a, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); d = E.load(path); assert d.share == 2
seg = {int(h): (int(s) * 10 + int(c)) % 2 for h, s, c in zip(d.hear, d.seg, d.col)} if d.col.max() else {int(h): int(s) % 2 for h, s in zip(d.hear, d.seg)}; late = torch.tensor([seg[k] for k in range(d.lines)] * 2, dtype=torch.float32); g = np.random.default_rng(77); old = E.Reader.record
def record(s, *k, **w): y = old(s, *k, **w); t = float(g.uniform(0, 2 * math.pi)); return y * torch.polar(torch.ones_like(late), late * t).to(y.device)[:, None]
E.Reader.record = record; os.makedirs('moving', exist_ok=True); link = f'moving/{os.path.basename(path)[:-5]}_moving.json'
if not os.path.exists(link): os.symlink(os.path.abspath(path), link)
E.run(link, st, a, n)
