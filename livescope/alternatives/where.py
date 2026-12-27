import math, numpy as np, torch, core as K
rad = lambda a: torch.deg2rad(torch.as_tensor(np.asarray(a, float)))
for d, nf in ((K.lvs34(), 153), (K.lvs34(False), 77)):
    m = K.Model(d, K.band(nf)); gp, gf = [q.ravel() for q in np.meshgrid(np.arange(-67.5, 67.6, .3), (-12, -7, -4, 0, 4, 7, 12), indexing='ij')]; nt = 2 ** math.ceil(math.log2(2.5 * nf))
    for a in (-40, 10, 50):
        Y = m.lines(30.48 * K.look(rad([a]), rad([0.]))); En = Y.abs().pow(2).sum().sqrt(); o = []; lag = []; e0 = []
        for i in range(0, len(gp), 700):
            W = m.lines(30.48 * K.look(rad(gp[i:i + 700]), rad(gf[i:i + 700]))); z = torch.einsum('tcf,gcf->gf', Y.conj(), W); p = torch.zeros(len(z), nt, dtype=z.dtype, device=z.device); p[:, :nf] = z; q = torch.fft.fft(p, dim=1).abs(); e = W.abs().pow(2).sum((1, 2)).sqrt(); o.append((q.amax(1) / e / En).cpu()); lag.append(q.argmax(1).cpu()); e0.append((e / En).cpu())
        g, l, e = (torch.cat(v).numpy() for v in (o, lag, e0)); far = np.abs(gp - a) > 2.6; k = np.argsort(-np.where(far | (np.abs(gf) > 6), g, 0))[:400]; seen = []
        for i in k:
            if all(abs(gp[i] - s[0]) > 4 or gf[i] != s[1] for s in seen): seen.append((round(gp[i], 1), gf[i], round(20 * math.log10(g[i]), 1), f'{((l[i] + nt // 2) % nt - nt // 2) / nt / ((K.F1 - K.F0) / (nf - 1)) * 1480 / 2 * 100:.0f} cm', f'heard at {20 * math.log10(e[i]):.0f} dB'))
            if len(seen) == 5: break
        print(d.name, 'speck at', a, '->', *seen, sep='\n     ')
