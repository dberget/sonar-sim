import torch, math
from dpca_closure_tracker import solve_dpca_trajectory_closure as solve
Z = torch.load('rough_dev.pt'); dt = .45 * 2e-3 / (2800 * 2 ** .5); R = {}
for z, yt, yi, top, xt, xi in Z:
    t0 = int(2 * (top - 40 - 30) * 2e-3 / 1480 / dt); tr = (yt[1:] - yt[:-1]) * 2
    for mx in (16., 34.):
        for sg in (1, -1):
            d = sg * solve(z, dt, 1480., t_gate=(t0, min(z.shape[-1], t0 + 1000)), max_step_heave_mm=mx)['dy_step_mm']; e = d - tr; R.setdefault(f'Gemini tracker, search +/-{mx:.0f} mm, sign {sg:+d}', []).append((e.pow(2).mean().sqrt().item(), (e.abs() > 4).float().mean().item()))
for k, v in R.items(): a = torch.tensor(v); print(f'{k:52s} median {a[:, 0].median():5.2f}   passes 2.5 mm: {int((a[:, 0] < 2.5).sum()):2d}/{len(a)}   bad steps {a[:, 1].mean() * 100:4.1f}%')
