from shallows import *
from atlas import chart,plt,ink,PdfPages,ScalarMappable,palette,norm,ft
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import patheffects as pe
a=np.load(out/'nominal.npz'); c=np.load(out/'cal_nominal.npz')
two='#bb3252';three='#582eb4'
def highlight(ax,z):
    w=smooth(z)/ft
    for k,col in ((2,two),(3,three)):
        if np.nanmin(w)<k:
            cs=ax.contour(x,y,w,[k],colors=[col],corner_mask=False,linewidths=1.7)
            cs.set_path_effects([pe.Stroke(linewidth=2.8,foreground='white'),pe.Normal()])
def zoom(ax,z,title,raw):
    ax.set_facecolor('#f3efe3')
    ax.contourf(x,y,water.astype(float),[.5,1.5],colors=['#abb6bc'])
    w=smooth(z)/ft
    ax.contourf(x,y,w,np.arange(25),cmap=palette,norm=norm,corner_mask=False)
    ax.contour(x,y,w,[4,5,6,7,8,9,10,11],colors=[ink],alpha=.6,linewidths=.5,corner_mask=False)
    if raw is not None:
        fit=np.isfinite(z)&~np.isfinite(raw)
        hatch=ax.contourf(x,y,fit.astype(float),[.5,1.5],colors='none',hatches=['////'])
        hatch.set_edgecolor('#a59470')
    highlight(ax,z)
    ax.contour(x,y,water.astype(float),[.5],colors=['#786e52'],linewidths=1)
    ax.set(xlim=(64,135),ylim=(104,146),xticks=[],yticks=[],aspect='equal')
    ax.spines[:].set_visible(False)
    ax.set_title(title,loc='left',size=14,weight='bold',pad=8)
    ax.plot([66,76],[107,107],lw=2,color=ink)
    ax.text(71,108,'10 m',ha='center',size=9)
with PdfPages(out/'shallow.pdf') as pdf:
    for mode in ['zoom','full']:
        f=plt.figure(figsize=(15,11.3))
        f.text(.045,.944,'Inside the shallows   /   island detail' if mode=='zoom' else 'Lake survey   /   one-foot contours',size=22,weight='bold')
        items=[Line2D([],[],color=two,lw=3,label='2 ft'),Line2D([],[],color=three,lw=3,label='3 ft'),Patch(color='#abb6bc',label='Missing data')]
        if mode=='zoom':items.append(Patch(facecolor='white',edgecolor='#a59470',hatch='////',label='Estimated from bank slope'))
        f.legend(handles=items,ncol=4,loc='upper left',bbox_to_anchor=(.038,.932),frameon=False,fontsize=12)
        for i,(label,z,raw) in enumerate([('Known terrain',Z,None),('Before   /   1 m depth cutoff',a['before'],None),('After   /   shallow passes, soundings only',c['both'],None),('After   /   soundings + shoreline estimate',c['both_fit'],c['both'])]):
            ax=f.add_axes([.045+.473*(i%2),.501-.409*(i//2),.44,.367])
            if mode=='zoom':zoom(ax,z,label,raw)
            else:chart(ax,z,label);highlight(ax,z)
        if mode=='full':
            f.colorbar(ScalarMappable(norm,cmap=palette),cax=f.add_axes([.05,.047,.9,.014]),orientation='horizontal',ticks=np.arange(0,25,2))
        else:f.text(.045,.048,'Example from the first survey start. The lower right panel estimates depths in nearshore gaps. The other panels retain gaps. All contours use the same 1.5 m smoothing.',size=11)
        f.savefig(out/(mode+'.png'),dpi=155)
        pdf.savefig(f);plt.close(f)
