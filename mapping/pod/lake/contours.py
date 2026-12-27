"""Display-only normalized smoothing. Restore every invalid cell before contouring."""
from plot import *
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable
from matplotlib.backends.backend_pdf import PdfPages
levels=np.arange(0,8,.5)
palette=LinearSegmentedColormap.from_list('soundings',['#fff6d5','#b8e9df','#7dd1d4','#3c9dc0','#1c618e','#153861'],len(levels)-1)
norm=BoundaryNorm(levels,palette.N)
mapped=np.load(root/'map17.npz')['depth']
def smooth(v):
    valid=np.isfinite(v)&water
    den=gaussian_filter(valid.astype(float),3)
    z=gaussian_filter(np.where(valid,v,0.),3)/den.clip(.00001)
    z[~valid]=np.nan
    return z
def chart(ax,v,details=False):
    z=smooth(v)
    ax.set_facecolor('#f1eee4')
    ax.contourf(x,y,water.astype(float),[.5,1.5],colors=['#aab2ba'])
    ax.contourf(x,y,z,levels,cmap=palette,norm=norm,corner_mask=False)
    ax.contour(x,y,water.astype(float),[.5],colors=['#69776e'],linewidths=1)
    ax.contour(x,y,z,np.arange(.5,7.5,1),colors=['#224f65']*4+['#b2d5e3']*3,linewidths=.48,alpha=.83,corner_mask=False)
    for k in range(1,8):
        if not np.nanmin(z)<k<np.nanmax(z): continue
        major=ax.contour(x,y,z,[k],colors=[ink if k<5 else '#f3fbff'],linewidths=.93,corner_mask=False)
        ax.clabel(major,fmt='%d',fontsize=10 if not details else 13,inline_spacing=3)
    ax.set_aspect('equal')
    ax.set(xlim=(24,357),ylim=(6,233),xticks=[],yticks=[])
    ax.spines[:].set_visible(False)
    ax.plot([40,90],[20,20],lw=2,color=ink)
    ax.text(65,24,'50 m',ha='center',size=10)
    ax.annotate('',xy=(44,208),xytext=(44,187),arrowprops={'arrowstyle':'-|>','facecolor':ink,'edgecolor':ink,'lw':1.4})
    ax.text(44,211,'N',ha='center',weight='bold',size=10)
def legend(fig,bounds):
    cb=fig.colorbar(ScalarMappable(norm,cmap=palette),cax=fig.add_axes(bounds),ticks=np.arange(8),orientation='horizontal')
    cb.ax.set_title('Depth below surface (m)',size=11,loc='left')
with PdfPages(root/'contours.pdf') as pdf:
    f=plt.figure(figsize=(16,7.7))
    f.text(.04,.921,'Lake contours   /   17 m survey lines',size=23,weight='bold')
    f.text(.04,.863,'Half-metre intervals   •   Labels every metre   •   Gray water has no soundings   •   Beige marks land',size=13)
    for i,(title,v) in enumerate([('Known terrain',Z),('Calibrated survey',mapped)]):
        a=f.add_axes([.04+i*.472,.176,.45,.625])
        a.set_title(title,loc='left',weight='bold',size=14,pad=8)
        chart(a,v)
    legend(f,[.04,.091,.449,.023])
    f.text(.512,.094,'Both displays use 1.5 m smoothing. Gaps stay open.\nSynthetic survey for comparison only.',size=12,linespacing=1.5)
    f.savefig(root/'contours.png',dpi=170)
    pdf.savefig(f)
    f=plt.figure(figsize=(14,11.2))
    f.text(.05,.934,'Calibrated lake survey',size=24,weight='bold')
    f.text(.05,.894,'17 m pass spacing    /    0.5 m contour interval    /    Gray indicates missing data',size=13)
    chart(f.add_axes([.05,.105,.90,.768]),mapped,True)
    legend(f,[.05,.046,.47,.014])
    f.text(.58,.046,'Synthetic lake   •   Display smoothing 1.5 m',size=12)
    f.savefig(root/'chart.png',dpi=185)
    pdf.savefig(f)
