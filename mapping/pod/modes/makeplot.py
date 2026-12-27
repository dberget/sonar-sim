from beam import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
ink='#122f41';gray='#465f70';blue='#22629f';green='#007c72';orange='#c85924'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c1cdd1'})
fig=plt.figure(figsize=(14,9))
fig.text(.055,.933,'How far can a side-facing pod steer?',weight='bold',fontsize=23)
fig.text(.055,.89,'20 m slant range   /   150 mm aperture   /   420–480 kHz   /   positive angle points along the boat',size=13)
for j,title in enumerate(['One fixed transmitter','Transmitter split like the receiver']):
    ax=fig.add_axes([.065+.482*j,.53,.405,.285])
    tx=manifold(1,20,grid)[:,:,0]
    for n,col in zip([1,2,4],[gray,blue,green]):
        v=manifold(n,20,grid)
        b=beam(v,440)
        power=10*np.log10(np.mean(abs(b*(tx if j==0 else b))**2,axis=1).clip(1e-8))
        ax.plot(grid,power,lw=2.2,c=col,label=f'{"ABC"[[1,2,4].index(n)]}   {n} section'+('s' if n>1 else ''))
    ax.axvline(1,c=orange,lw=1.6,ls='--')
    ax.set(xlim=(-2.5,3.5),ylim=(-36,1),xlabel='Angle from broadside (degrees)',ylabel='Two-way response (dB)' if not j else '')
    ax.grid(axis='y',alpha=.22);ax.set_title(title,weight='bold',fontsize=14,loc='left',pad=9)
    ax.legend(loc='lower right',fontsize=9,framealpha=.96)
    ax.text(1.09,-4,'1° requested',size=10,color=orange)
ax=fig.add_axes([.065,.133,.885,.266])
d=np.genfromtxt(out/'heldout.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
for j,(label,t,snr,col) in enumerate([('14 in, 25 dB','14in',25,green),('14 in, 35 dB','14in',35,blue),('25–50 cm, 25 dB','mixed',25,'#86bbb4')]):
    r=d[(d['trial']==t)&(d['snr']==snr)]
    xx=np.arange(len(r))+(j-1)*.245
    ax.bar(xx,r['pair_pct'],.23,label=label,color=col)
    for xc,p in zip(xx,r['pair_pct']): ax.text(xc,p+1,f'{p:.1f}',ha='center',size=9)
ax.set_xticks(np.arange(len(r)),[str(t) for t in r['sections']])
ax.set(ylim=(0,112),ylabel='Pairs resolved (%)',xlabel='Sections per receive row')
ax.axhline(90,linestyle=':',lw=1,c=orange)
ax.set_title('Fish-body simulations at 20 m   /   fresh trials',weight='bold',fontsize=14,loc='left',pad=8)
ax.legend(loc='upper right',bbox_to_anchor=(1,1.21),ncol=3,frameon=False,fontsize=10)
fig.text(.065,.022,'500 pairs per condition. Known range and elevation, single ping, no bottom clutter. The lower chart uses a fixed transmitter and a nine-bin decoder.',size=11)
fig.savefig(out/'comparison.png',dpi=150)
