"""Same 3D lakes, imperfect hardware: mismatched receivers, crosstalk, wrong sound speed, worse roll, and fewer receivers."""
import json, math, sys, time, torch, lake3d as L3
from lake3d import *
CFG = {}; base_ping, base_angles = L3.ping, L3.angles
def bad_ping(lake, *a):
    z = base_ping(lake, *a); g = G(int(lake.h[0][0] * 1e4)); r = lambda: torch.randn(M, generator=g, dtype=D)  # one faulty array per lake, fixed for the whole pass
    gain = 10 ** (CFG['gain_db'] * r() / 20) * torch.exp(1j * CFG['phase_deg'] * math.pi / 180 * r()); z = z * gain[:, None]
    if CFG['cross']: X = torch.eye(M, dtype=Cx) + CFG['cross'] * torch.exp(torch.tensor(2j)) * (torch.diag(torch.ones(M - 1), 1) + torch.diag(torch.ones(M - 1), -1)).to(Cx); z = X @ z
    return z
def sub_angles(z, how):
    if len(how) < 3: return base_angles(z, how)
    n = how[2]; R = sm(z[:n, None] * z[None, :n].conj()).permute(2, 0, 1); S = ST[:n]
    if how[1] == 'plain': P = torch.einsum('ma,tmn,na->ta', S.conj(), R, S).real
    else: tr = R.diagonal(dim1=-2, dim2=-1).real.mean(-1); P = 1 / torch.einsum('ma,tmn,na->ta', S.conj(), torch.linalg.inv(R + (.05 * tr + 1e-30)[:, None, None] * torch.eye(n, dtype=D)), S).real.clamp(min=1e-30)
    Pd = P.masked_fill(ELS < math.radians(2), 0); k = Pd.argmax(-1).clamp(1, len(ELS) - 2); a, b, d = (torch.log(P.gather(-1, (k + j)[:, None])[:, 0]) for j in (-1, 0, 1)); return ELS[k] + (.5 * (a - d) / (a - 2 * b + d)).nan_to_num().clamp(-1, 1) * math.radians(1.5), Pd.amax(-1) > 2 * P.median(-1).values
L3.ping, L3.angles = bad_ping, sub_angles
L3.METHODS.clear(); L3.METHODS.update({'3 receivers, phase': ('phase', [0, 1, 4]), '4 receivers, plain': ('beam', 'plain', 4), '4 receivers, adaptive': ('beam', 'mvdr', 4), '6 receivers, plain': ('beam', 'plain', 6), '6 receivers, adaptive': ('beam', 'mvdr', 6)})
OK = dict(gain_db=0., phase_deg=0., cross=0.); sea = (4., 'hump', .03, 1., 2.)
CASES = {'perfect receivers': (OK, .3), 'typical mismatch (1 dB, 10 deg)': (OK | dict(gain_db=1., phase_deg=10.), .3), 'bad mismatch (2 dB, 25 deg)': (OK | dict(gain_db=2., phase_deg=25.), .3), 'mismatch + crosstalk 15%': (OK | dict(gain_db=1., phase_deg=10., cross=.15), .3), 'cheap roll sensor (1 deg)': (OK, 1.)}
if __name__ == '__main__':
    O = {}; t0 = time.time(); seeds = [900] if '--quick' in sys.argv else range(20, 26)
    for k, (cfg, roll) in [c for c in CASES.items() if not any(a[0] != '-' for a in sys.argv[1:]) or any(a in c[0] for a in sys.argv[1:] if a[0] != '-')]:
        CFG.clear(); CFG.update(cfg); O[k] = L3.table([L3.one_pass(s, *sea, roll) for s in seeds]); print('==', k, round(time.time() - t0), 's', flush=True); [print('  ', m, v, flush=True) for m, v in O[k].items()]; json.dump(O, open('results_stress' + ''.join('_' + a for a in sys.argv[1:] if a[0] != '-') + '.json', 'w'), indent=1)
    print('DONE')
