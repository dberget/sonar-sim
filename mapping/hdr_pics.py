"""Side-by-side pictures from hdr.py. Scenes are the first ones after the practice set, in order, not chosen by how well they turned out. Usage: python hdr_pics.py <hdr.pt> <out folder>"""
import math, sys, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = torch.load(sys.argv[1], weights_only=False); Y, Z = R['Y'].numpy(), R['Z'].numpy(); ROWS = [('1 flash', 'One ping'), ('12 identical flashes', '12 identical pings'), ('full HDR: loudness + pitch + angle', 'Mixed loudness, pitch and angle'), ('motion: fish drifting 1 cm a second', 'What moved (fish drifting 1 cm/s)')]
plt.rcParams.update({'font.family': 'Avenir Next', 'font.size': 12, 'text.color': '#12303a', 'axes.labelcolor': '#12303a', 'xtick.color': '#536a72', 'ytick.color': '#536a72'})
for YB in sorted({k[2] for k in R['keep']}):
    for rig in sorted({k[1] for k in R['keep']}):
        S = sorted([k for k in R['keep'] if k[1] == rig and k[2] == YB], key=lambda k: k[0])[:3]; fig, ax = plt.subplots(len(S), 4, figsize=(16, 3.35 * len(S) + .9), sharex=True, sharey=True, constrained_layout=True)
        for i, (seed, _, _, pics, a, B, F) in enumerate(S):
            for j, (n, title) in enumerate(ROWS):
                g, how = R['best'][rig, YB, 'good recorder', n]; v = pics['good recorder', n, g][how].reshape(len(Y), len(Z)).T.numpy() * 10 / math.log(10); x = ax[i, j]; top = v.max(); im = x.imshow(v, extent=(Y[0] - .02, Y[-1] + .02, Z[-1] + .02, Z[0] - .02), cmap='magma', vmin=top - 35, vmax=top, aspect='equal', interpolation='bilinear'); x.add_patch(plt.Circle((0, B[2]), a, fill=False, color='white', lw=1.3, ls='--')); x.axhline(4, color='white', lw=1, ls=':'); x.plot(F[1] - YB, F[2], 'o', ms=20, mfc='none', mec='#4af0c0', mew=1.8); x.set_ylim(4.02, 2.2)
                if i == 0: x.set_title(title, fontsize=14, fontweight='bold', loc='left')
                if j == 0: x.set_ylabel(f'Scene {i + 1}\ndepth, m')
                if i == len(S) - 1: x.set_xlabel('distance from boulder center, m')
        cb = fig.colorbar(im, ax=ax, shrink=.6, pad=.01); cb.set_label('dB, top of each picture = 0' if False else 'brightness, dB below the brightest spot'); cb.set_ticks([top - 35, top - 25, top - 15, top - 5, top]); cb.set_ticklabels(['-35', '-25', '-15', '-5', '0'])
        fig.suptitle(f'Fish beside a boulder, {YB:.0f} m away. {rig[0].upper() + rig[1:].replace("flash rig", "rig")}. Dashed: boulder. Green ring: where the fish really is. Simulated.', fontsize=15, x=.01, ha='left'); f = f"{sys.argv[2]}/hdr-{YB:.0f}m-{'flash-rig' if 'flash' in rig else 'our-plan'}.png"; fig.savefig(f, dpi=110, facecolor='white'); print(f)
