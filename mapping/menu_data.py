"""Lakes recorded by every sensor on a big menu at once, so choose.py can decide which are worth having. 30 receiver spots, 5 senders fired in turn, 8 bands of 60 kHz from 200 kHz to 950 kHz.
Same water, fish and rocks as votes_data.py: boulders, branches, plain mud, weed beds, brush piles, drop-offs, and minnow schools to be ignored. Nothing moves. Usage: python menu_data.py <processes> <folder> [lakes]"""
import math, os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
import torch; torch.set_num_threads(1)
import votes_data as V, quiet as Q, hdr as H
from hdr import D, C, c, pi
MM = [0, 2, 4, 7, 11, 16, 22, 30, 40, 52, 66, 82, 100, 120, 145, 175, 210, 250, 300, 360, 430, 510, 600, 700, 800, 900, 1000]; BANDS = [200e3, 270e3, 390e3, 450e3, 510e3, 630e3, 810e3, 950e3]
V.FB = BANDS; V.K0 = [int(round(f / V.DF)) for f in BANDS]; V.SIG, V.AMP = [V._w(f, 2) for f in BANDS], [V._w(f, 1) for f in BANDS]; NT = 500   # 125 kHz samples, about 3 m of range
far = lambda z: torch.tensor([[-1.2, z]], dtype=D); RX = torch.cat([Q.bar(MM), far(.5), far(.52), far(.56)]); TX = torch.cat([Q.bar([0, 82, 300, 900]), far(.5)]); KINDS = [0, 4, 10, 11, 12, 13, 14, 1]
def cut(X, YB, T0, NFL): y = V.base(X); i0 = int((2 * (YB - 1.35) / c - T0) * 1e6); y = y[..., i0:i0 + NT * 8:8] / torch.tensor(NFL, dtype=D)[:, None] ** .5; return torch.view_as_real(y.to(torch.complex64)).clamp(-6e4, 6e4).half().cpu(), i0
def job(a_):
    seed, kind, path = a_
    if os.path.exists(path): return
    Q.calibrate(); g = torch.Generator().manual_seed(seed + 9); YB = 8 + 14 * torch.rand(1, generator=g, dtype=D).item(); T0 = max(0., 2 * (YB - 5.2) / c); parts, balls = V.lake(seed, YB, kind); a, B = balls[0]; u = torch.rand(len(RX) + len(TX), len(BANDS), 2, generator=g, dtype=D) * 2 - 1; fl = 10 ** (u[..., 0] / 20) * torch.exp(1j * math.radians(5) * u[..., 1]); cal = fl[len(RX):][:, None, :, None] * fl[None, :len(RX), :, None]
    nf = [v.item() for v in V.base(V.noise((64,), torch.Generator().manual_seed(1), 12)).abs().pow(2).mean((0, 2))]; X0 = V.field(parts, a, B, TX, RX, T0); nz = lambda: V.noise((len(TX), len(RX)), g, 12); r0, i0 = cut(X0 * cal + nz(), YB, T0, nf); R, T = [r0], [(-9., -9., 0., 0., 0., -1.)]
    for k in range(2): f_, F, d, L, yaw, sp = V.fish(seed * 10 + k, YB, balls); R.append(cut((X0 + V.field([f_], a, B, TX, RX, T0)) * cal + nz(), YB, T0, nf)[0]); T.append((F[1].item() - YB, F[2].item(), d, L, yaw, sp))
    torch.save(dict(raw=torch.stack(R), fish=torch.tensor(T, device='cpu'), YB=YB, T0=T0, i0=i0, kind=kind), path + '.tmp'); os.replace(path + '.tmp', path)
if __name__ == '__main__':
    import torch.multiprocessing as mp; d = sys.argv[2]; os.makedirs(d, exist_ok=True); N = int(sys.argv[3]) if len(sys.argv) > 3 else 640; t0 = time.time(); todo = [(s0 + i, KINDS[i % 8], f'{d}/{n}-{i:04d}.pt') for n, s0, m in (('limit', 300000, N // 8), ('check', 310000, N // 12), ('test', 320000, N // 4), ('train', 330000, N)) for i in range(m)]
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as p:
        for i, _ in enumerate(p.imap_unordered(job, todo)):
            if i % 40 == 39: print(i + 1, 'of', len(todo), f'{time.time() - t0:.0f} s', flush=True)
    print('DONE')
