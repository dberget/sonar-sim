"""Is the spotlight result real? Same model aims on new lakes, read four ways: the true spotlight pictures; blank ones; ones from a different lake; and true pictures with the 'where we pointed' hint removed. Only the first should do well, the last should nearly match it.
Also: no network at all, just the loudest spot in the spotlight pictures above the lake bed's angle. Usage: python cheat.py <rounds>"""
import sys, torch, zoom as Z
torch.set_grad_enabled(False); net = Z.Reader().to(Z.dev); net.load_state_dict(torch.load('reader.pt')); net.eval(); R = {}; last = None
def ask(wide, zs, aims, hint=True): x = Z.stack(wide, zs, aims, 1); (x[-2].zero_() if not hint else None); return net(x[None])[0]
for i in range(int(sys.argv[1])):
    for kn, kind in enumerate(Z.KINDS):
        w = Z.Water(kind, 1700000 + 100 * i + kn, (0, 2, 1, 2)[i % 4]); wide = Z.pic(w.hear(Z.lamp())); aims, zs = [], []
        for q in range(2):
            m = torch.sigmoid(ask(wide, zs, aims)).amax(0)
            if q: m = torch.where((Z.EL.to(Z.dev) - aims[0]).abs() < .6, m * .5, m)
            aims.append(Z.EL[int(m.argmax())].item()); zs.append(Z.pic(w.hear(Z.lamp(aims[-1]))))
        def put(n, m): k = int(m.argmax()); r, e = Z.RS[k // m.shape[1]].item(), Z.EL[k % m.shape[1]].item(); R.setdefault(n, []).append((w.count, m.max().item(), abs(r - w.r) < .2 and abs(e - w.el) < .75, kind))
        put('wide picture only', net(Z.stack(wide, [], [], 1)[None])[0]); put('true spotlights', ask(wide, zs, aims)); put('blank spotlights', ask(wide, [torch.zeros_like(wide)] * 2, aims)); put('true, no pointing hint', ask(wide, zs, aims, False)); last and put("another lake's spotlights", ask(wide, last, aims)); last = zs; put('no network, loudest spot', torch.stack(zs).amax((0, 1)) * (Z.EL.to(Z.dev) < 9)[None])
print(f"{'':28s} found at 5% false alarms | right spot, ignoring false alarms")
for n, v in R.items(): E = sorted(s for c, s, h, k in v if c == 0); cut = E[int(.95 * len(E))]; P = [q for q in v if q[0]]; print(f'{n:28s} {100 * sum(h and s > cut for c, s, h, k in P) / len(P):4.0f}% | {100 * sum(h for c, s, h, k in P) / len(P):4.0f}%   ({len(P)} lakes with fish, {len(E)} without)')
