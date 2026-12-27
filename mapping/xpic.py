"""Finished Brush X-ray pictures from xgen.py's piles, in the layout pictures/xray_pic.py reads. Usage: python xpic.py <pile.pt> <out.pt>"""
import sys, torch, xtry as T
torch.set_grad_enabled(False); r = torch.load(sys.argv[1]); s = r['q'].shape; out = dict(L=r['L'], F=r['F'], Rf=r['Rf'], ef=r['ef'], out={}, imgs={})
for b, v0 in r['boats'].items():
    v0 = v0.to(T.dev)
    for pl, ix in T.PL.items():
        st, xr = [], []
        for fishy in (None, 3, 4): v = v0[ix].sum(0) + (v0[fishy] if fishy else 0); v, _ = T.steady(v, r['f'], r['e']); a = T.SM(v.abs().pow(2).mean(1), s); m = T.SM(T.moving(v, 8, 2), s); st.append(a.cpu()); xr.append((m / (a + 3e-3 * a.max())).cpu())
        out['imgs'][f'{b} | {pl}'] = dict(still=torch.stack(st), xray=torch.stack(xr), q=r['q'], e=r['e'])
torch.save(out, sys.argv[2])
