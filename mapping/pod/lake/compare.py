from plot import *
fig=plt.figure(figsize=(14,8))
fig.text(.055,.929,'How much of the lake can we map?',fontsize=22,weight='bold')
fig.text(.055,.883,'One starting position per map   /   Gray cells have no measurement   /   Same depth colors as the terrain comparison',fontsize=12)
for j,step in enumerate([15,24,40]):
    ax=fig.add_axes([.055+j*.313,.479,.29,.338])
    m=np.load(root/f'map{step}.npz')
    draw(ax,m['depth'],f'{step} m spacing')
ax=fig.add_axes([.065,.128,.62,.278])
normal=read('normal')
for case,field,label,color in [('normal','deep_good','Water at least 1.2 m deep',green),('normal','good','Whole lake',ink),('weak','good','Whole lake, weak echoes',coral)]:
    a=read(case)
    assert len(a)==296
    xx=np.unique(a['spacing'])
    yy=np.array([a[field][a['spacing']==s] for s in xx])
    ax.fill_between(xx,yy.min(1),yy.max(1),alpha=.12,color=color)
    ax.plot(xx,yy.mean(1),color=color,label=label,linewidth=2.2)
ax.axhline(90,ls='--',color='#7d8d96',lw=1)
ax.set(xlim=(10,48),ylim=(55,100),yticks=[60,70,80,90,100],yticklabels=['60%','70%','80%','90%','100%'],xlabel='Distance between passes (m)')
ax.set_title('Share of cells within 20 cm of the true depth',loc='left',fontweight='bold')
ax.legend(loc='center left',bbox_to_anchor=(1.03,.55),frameon=False)
fig.text(.065,.019,'Lines average eight starting positions. Bands show the full range. Missing cells count as failures. At 50 m the overlap cannot resolve the common roll offset.',fontsize=10)
fig.savefig(root/'spacing.png',dpi=150)
