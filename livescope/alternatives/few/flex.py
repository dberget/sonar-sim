"""Pitch-steered layouts with few receive lines. Pieces sit in three strips. Each strip can be spread over a few columns and cut into a few segments; every column-and-segment group has two lines: one for the 0 and 180 degree pieces (180 wired backwards), one for 90 and 270.
Sending is separate: every piece sends; 'defocus' bends the send sideways so spread-out columns still light the 20 degree view."""
import json, math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..'))
import numpy as np, torch
import core as K, families as M


class Flex(K.Design):
    def __init__(s, name, p, strip, idx, col, seg, defocus=0., pairs=True, share=1):
        K.Design.__init__(s, name, p, 'edge', None); s.stripno, s.idx, s.col, s.seg, s.defocus, s.pairs, s.share = strip, idx, col, seg, defocus, pairs, share; ph = idx % 4; g = (strip * 100 + col) * 100 + seg; q = g * 4 + (ph % 2 if pairs else ph); s.hear = np.unique(q, return_inverse=True)[1]; s.sign = np.where(pairs & (ph >= 2), -1., 1.); s.lines = int(s.hear.max()) + 1; s.amps = s.lines // share; s.pings = 2 * share
        x = s.p[:, 0]; mid = np.array([x[strip == k].mean() for k in strip]) if len(set(np.round(s.p[:, 3], 3))) > 1 else np.full(len(x), x.mean()); w = x - mid; s.bend = (w / max(np.abs(w).max(), 1e-9)) ** 2 * defocus; s.sends = len(np.unique(np.stack([ph % 2 + 2 * strip, np.round(s.bend, 4) * 1e4], 1), axis=0)); s.line = np.zeros(len(x), int)   # 'line' only tells the scorer this is a wired design

    def table(s): return [dict(x=round(a[0], 4), y=round(a[1], 4), z=round(a[2], 4), width=round(a[5], 4), height=round(a[6], 4), facing_tilt_deg=round(a[3], 4), facing_side_deg=0., line=int(s.hear[i]), phase_deg=int(s.idx[i] % 4) * 90, strip=int(s.stripno[i]), index=int(s.idx[i]), column=int(s.col[i]), segment=int(s.seg[i])) for i, a in enumerate(s.p)]


Base = K.Model


class Model(Base):
    def __init__(s, d, f, dv=None):
        flex = isinstance(d, Flex); ln = d.line; d.line = None if flex else ln; Base.__init__(s, d, f, dv); d.line = ln; s.flex = flex
        if flex: t = lambda a, k=None: torch.tensor(a, dtype=k or s.ft, device=s.dv); ph = t(d.idx % 4) * math.pi / 2; b = t(d.bend) * 2 * math.pi; s.send = torch.stack([torch.polar(torch.ones_like(ph), g * ph + b) for g in (1, -1)]); s.ear, s.sg, s.q = None, t(d.sign), t(d.hear, torch.long); s.norm = torch.zeros(d.lines, device=s.dv, dtype=s.ft).index_add_(0, s.q, torch.ones_like(s.sg)).sqrt()

    def lines(s, P, c=K.C, err=None):
        if not s.flex: return Base.lines(s, P, c, err)
        h = s.pieces(P, c); lam = c / s.f; h = h if err is None else h * err[None, :, None]; R = torch.zeros(len(h), s.d.lines, len(s.f), dtype=h.dtype, device=s.dv).index_add_(1, s.q, h * s.sg[None, :, None]) / s.norm[None, :, None]; return torch.cat([R * ((h * s.send[k][None, :, None]).sum(1) / math.sqrt(K.N) / lam / math.sqrt(2 * s.d.share))[:, None] for k in (0, 1)], 1)


def judge(d, nf=77, **k):
    old = K.Model; K.Model = Model
    try: return K_judge(d, nf, **k)
    finally: K.Model = old


K_judge = K.judge; ST, IX = np.repeat(np.arange(3), 156), np.tile(np.arange(156), 3)


def lvs34(pairs=False, S=1): d = K.lvs34(); return Flex('LVS34' + (' in pairs' if pairs else ' as wired') + (f', {S} segments' if S > 1 else ''), d.p, ST, IX, 0 * IX, IX * S // 156, pairs=pairs)


def build(q):                           # q: face ('X' or 'same'), cols, segs, order, seed, span or lanes, wc, defocus, share
    g = np.random.default_rng(q['seed']); m, S = q['cols'], q['segs']; n = np.arange(156)
    if m == 1: c = np.zeros((3, 156), int)
    elif q['order'] == 'blocks': c = np.stack([(n // (4 * q.get('block', 1))) % m] * 3)
    elif q['order'] == 'shuffled fours': c = np.stack([np.concatenate([g.permutation(m) for _ in range(40)])[n // 4] for _ in range(3)])
    else: c = np.stack([np.concatenate([np.repeat(g.permutation(m)[:, None], 4, 1).T[g.permuted(np.tile(np.arange(m), (4, 1)), axis=1), np.arange(4)[:, None]].T.reshape(-1) if False else g.permuted(np.tile(np.arange(m), (4, 1)), axis=1).T.reshape(-1) for _ in range(156 // (4 * m) + 1)])[:156] for _ in range(3)])   # each phase visits every column once, in a random order
    room = 13.9 - q['wc'] if q['face'] == 'X' else q.get('room', 0.); off = (np.arange(m) / max(m - 1, 1) - .5) * q['span'] * room; dx = [off[c[k]] for k in range(3)]
    if q['face'] == 'X': p = M.xstrips(22.5, 14.2, q['wc'], dx=dx)
    else:
        L = np.array(q['lanes']); p = np.concatenate([M.xstrips(q['tilt'], 0., q['wc'])[312:] if q['tilt'] > 0 else M.xstrips(0., 0., q['wc'])[156:312] for _ in range(3)]); p[:, 0] = np.repeat(L, 156) + np.concatenate(dx)
    return Flex(f"{q['face']}, {m} columns x {S} segments", p, ST, IX, c.ravel(), IX * S // 156, q['defocus'], True, q.get('share', 1))


def save(d, f, **extra): ok, gap, hit = d.fit(); assert ok and not hit, (gap, hit); json.dump(dict(name=d.name, use='edge', lines=d.lines, receive_lines=d.amps, sending_lines=d.sends, pings_per_picture=d.pings, piece_depth_mm=d.depth, shell_gap_mm=gap, line_note='each line adds its 0 (or 90) degree pieces and subtracts its 180 (or 270) degree ones', defocus=d.defocus, share=d.share, pairs=d.pairs, frame='x across, y along the fan toward the bow, z out of the window, mm; tilt toward +y, degrees', **extra, pieces=d.table()), open(f, 'w'), indent=0)


def load(f): o = json.load(open(f)); t = o['pieces']; v = lambda k: np.array([a[k] for a in t]); return Flex(o['name'], [[a['x'], a['y'], a['z'], a['facing_tilt_deg'], 0, a['width'], a['height']] for a in t], v('strip'), v('index'), v('column'), v('segment'), o['defocus'], o['pairs'], o['share'])
