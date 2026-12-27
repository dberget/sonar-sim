"""Reads the real LVS34 pane frames (kept outside the repo) into angle summaries only, no pixels. Even 30-second blocks = practice (a), odd = held out (b).
Usage: python -I real_map.py <folder with pane pngs> <calibration json> <out.npz>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from measure import level, straight
F = {0: [], 1: []}
for f, c in json.load(open(sys.argv[2])):
    if not c or c[0] < 1.4 or abs(c[7] - 5.25) > .6: continue
    F[(int(f[1:]) // 15) % 2].append((level(np.asarray(Image.open(f'{sys.argv[1]}/{f}.png').convert('RGB')))[:318], (c[3], c[5], c[2], c[4])))
O = {}
for k, n in ((0, 'a'), (1, 'b')): O |= {f'{q}_{n}': v for q, v in straight(F[k]).items()}; print(n, len(F[k]), 'frames')
np.savez(sys.argv[3], **O); print('blur', np.round(O['w_a'], 1)[::3]); print('    ', np.round(O['w_b'], 1)[::3]); print('flicker', np.round(O['flick_a'], 3)[::4])
