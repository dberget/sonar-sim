"""Mini crew that picks its own few ears. The 12 stacked receivers of crew.py's lakes, two pings, only the 390, 450 and 510 kHz ranges. Receivers are unplugged at random while it learns, so one model copes with any set.
Then the least useful ear is dropped, one at a time (chosen on 'check' lakes by training loss), and the survivors are graded on 'test' and 'open' lakes, with the alarm level set on 'limit' lakes.
One shared model, so every number is a bit lower than a model trained for that set alone. All ears are in one vertical stack, the fish is dead ahead and nothing moves: says nothing about side-by-side receivers.
Usage: python ears.py <data folder> <training lakes> <passes>"""
import glob, inspect, json, random, sys, time
d, nl, EP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = ['crew.py', d, str(EP), '2']
import torch, torch.nn as nn, torch.nn.functional as Fn
import listen as Li, crew as Cw
src = inspect.getsource(Cw.Crew)
def swap(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
swap("nn.Conv2d(F * 6 + 12 + 1 + w, 48, 1)", "nn.Conv2d(F * 6 + 12 + 1 + 12 + w, 48, 1)"); swap("        return w / (w.pow(2)", "        w = w * torch.tensor([0., 1., 1., 1., 0., 0.], device=w.device)[None, :, None, None]\n        return w / (w.pow(2)")
swap("* .7071; v = torch.gather(", "* .7071; e = e * (s.mk * 12 / s.mk.sum())[None, :, None, None, None]; v = torch.gather("); swap("(re ** 2 + im ** 2).mean((1, 3)) + .5", "(re ** 2 + im ** 2).mean((1, 3)) * s.mk.mean() + .5"); swap("dep, h], 1)", "dep, s.mk[None, :, None, None].expand(B, -1, NY, NZ), h], 1)")
exec(src, Cw.__dict__); Crew, DEV, NP = Cw.Crew, Cw.DEV, Cw.NP; MM = [round((v - Li.ROW[0].item()) * 1e3) for v in Li.ROW.tolist()]
def some(n, k): fs = sorted(glob.glob(f'{d}/{n}-*.pt')); g0 = glob.glob; Li.glob.glob = lambda p: fs[:k]; D = Li.load(n); Li.glob.glob = g0; return D
def ears(net, S): net.mk = torch.tensor([1. if i in S else 0. for i in range(12)], device=DEV)
loss = lambda o, t: (Fn.binary_cross_entropy_with_logits(o, t, reduction='none') * (1 + 40 * t)).mean()
if __name__ == '__main__':
    t0 = time.time(); log = lambda *a: print(f'{(time.time() - t0) / 60:4.1f} min', *a, flush=True); S = {n: some(n, k) for n, k in (('train', nl), ('check', 60), ('limit', 100), ('test', 100), ('open', 100))}; G = {n: [Cw.geometry(a, b, i) for a, b, i in zip(D['YB'], D['T0'], D['i0'])] for n, D in S.items()}; log({n: len(D['fish']) for n, D in S.items()}, DEV)
    torch.manual_seed(0); r = random.Random(0); net = Crew('pilot').to(DEV); D = S['train']; KS = [(i, v) for i in range(len(D['fish'])) for v in range(4)]; bs = 16; nb = len(KS) // bs; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EP * nb)
    for e in range(EP):
        net.train(); p = torch.randperm(len(KS)).tolist(); tot = 0.
        for j in range(nb):
            ears(net, r.sample(range(12), r.choice((2, 3, 3, 4, 4, 6, 8, 12)))); *x, t = Cw.batch(D, G['train'], [KS[q] for q in p[j * bs:(j + 1) * bs]], True); o = net(*x); l = loss(o, t[:, None].expand_as(o)); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot += l.item()
        if e % 3 == 2 or e == EP - 1: log(f'pass {e + 1} of {EP}: loss {tot / nb:.4f}')
    torch.save(net.state_dict(), 'results/ears.pt')
    f = S['check']['fish'].flatten(0, 1); T = torch.exp(-((Cw.yy[None] - f[:, 0, None, None]) ** 2 + (Cw.zz[None] - f[:, 1, None, None]) ** 2) / (2 * .08 ** 2)); memo = {}
    def hard(E):
        E = tuple(sorted(E))
        if E not in memo: ears(net, E); memo[E] = loss(Cw.run(net, S['check'], G['check'])[:, -1], T).item()
        return memo[E]
    cur = tuple(range(12)); path = {12: cur}
    while len(cur) > 2: cur = min((tuple(i for i in cur if i != k) for k in cur), key=hard); path[len(cur)] = cur
    log('dropped ears one at a time; order of survival, mm from the top:', {n: [MM[i] for i in path[n]] for n in (6, 4, 3, 2)})
    def exam(E):
        ears(net, E); lm = Cw.run(net, S['limit'], G['limit'])[:, -1]; fl = S['limit']['fish'].flatten(0, 1); v = Cw.peaks(lm, fl)[0][fl[:, 0] < -5]; q = [Cw.score(Cw.run(net, S[n], G[n])[:, -1], S[n], v) for n in ('test', 'open')]; return [sum(a[k] for a in q) / 2 for k in (0, 1)]
    O = {}; print('\nFish found on 200 new lakes (600 fish, so give or take about 2 to 3) | false alarms')
    for n in (12, 8, 6, 4, 3, 2):
        sets = {'crew kept': path[n]}
        if n < 12: st = [round(i * 11 / (n - 1)) for i in range(n)]; sets |= {'spread evenly': tuple(st), 'bunched together': tuple(range(6 - n // 2, 6 - n // 2 + n))}
        for k, E in sets.items(): a, b = exam(E); O[f'{n} | {k}'] = dict(found=a, false=b, mm=[MM[i] for i in E]); print(f'  {n:2d} ears, {k:17s} {a:4.0f}% | {b:3.0f}%   at {[MM[i] for i in E]} mm', flush=True)
        if n in (4, 3, 2): q = [exam(r.sample(range(12), n))[0] for _ in range(4)]; O[f'{n} | random'] = dict(found=sum(q) / 4, each=q); print(f'  {n:2d} ears, 4 random picks   {sum(q) / 4:4.0f}%        from {min(q):.0f} to {max(q):.0f}%', flush=True)
    json.dump(O, open('results/results_ears.json', 'w'), indent=1); log('DONE')
