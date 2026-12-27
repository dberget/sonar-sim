"""Why does drifting spoil the Brush X-ray? Same pile, sticks only, boat sliding 1 cm/s in one direction at a time. Sideways is the suspect: the strip cannot tell left from right, so sticks on both sides blend in one spot, and sliding sideways moves
them by different amounts. Also tries a pile squeezed to 4 inches wide, where sideways sliding should do no harm. Usage: python xwhy.py"""
import math, torch, xray as X, garmin as M, xgen as Gn, xtry as T
from hdr import D
torch.set_grad_enabled(False); t = torch.arange(X.NP, dtype=D) * X.DT
def left(s, dirn, squeeze=1., yaw=0.):
    R = math.hypot(s['YB'], 3.); t0 = 2 * (R - 2.2) / X.c; nt = int(4.6 * 2 / X.c * M.FS) // M.DEC * M.DEC; P, A = s['brush']; P = P * M.V(squeeze, 1., 1.); pos = torch.zeros(X.NP, 4, dtype=D); pos[:, :3] = t[:, None] * .01 * M.V(*dirn); v, q, e, f = Gn.beams(M.echoes(P, A, X.U, pos, t0, nt, True)[None], pos, t0, R); v = v[0].to(T.dev); vs, _ = T.steady(v, f, e); sh = q.shape; return 10 * math.log10((T.SM(T.moving(vs, 16, 2), sh).mean() / T.SM(vs.abs().pow(2).mean(1), sh).mean()).item())
for seed in (70000, 70001):
    s = X.scene(seed); print(seed, 'still scene left over, dB (lower is better):', ', '.join(f'{n} {left(s, d, w):.1f}' for n, d, w in (('toward the pile', (0, 1, 0), 1.), ('up and down', (0, 0, 1), 1.), ('sideways', (1, 0, 0), 1.), ('sideways, pile only 4 in wide', (1, 0, 0), .08))), flush=True)
