from validate import *
from plot import plt,ink
from matplotlib.colors import LinearSegmentedColormap,BoundaryNorm
from matplotlib.cm import ScalarMappable
from matplotlib.backends.backend_pdf import PdfPages
ft=.3048
levels=np.arange(0,25)
palette=LinearSegmentedColormap.from_list('depths',['#fff4c7','#bdebd7','#73ced0','#3596b5','#225080','#142e54'],24)
norm=BoundaryNorm(levels,24)
def frame(ax,title):
    ax.set_facecolor('#f3efe3')
    ax.set_aspect('equal')
    ax.set(xlim=(18,357),ylim=(6,233),xticks=[],yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_title(title,loc='left',weight='bold',size=13,pad=7)
    ax.plot([37,87],[20,20],lw=2,color=ink)
    ax.text(62,24,'50 m',ha='center',size=9)
    ax.annotate('N',xy=(40,215),xytext=(40,186),ha='center',weight='bold',arrowprops={'arrowstyle':'-|>','color':ink})
def chart(ax,z,title,big=False):
    frame(ax,title)
    w=smooth(z)/ft
    ax.contourf(x,y,water.astype(float),[.5,1.5],colors=['#9fa9ad'])
    ax.contourf(x,y,w,levels,cmap=palette,norm=norm,corner_mask=False)
    ax.contour(x,y,water.astype(float),[.5],colors=['#777760'],linewidths=.85)
    for k in range(1,24):
        if k<np.nanmin(w) or k>np.nanmax(w):continue
        c=ax.contour(x,y,w,[k],colors=[ink if k<14 else 'white'],linewidths=.82 if k%5==0 else .38,alpha=1 if k%5==0 else .72,corner_mask=False)
        if k%5==0:ax.clabel(c,fmt='%d',fontsize=11 if big else 9,inline_spacing=3)
def route(ax,title,data,kind,n):
    frame(ax,title)
    ax.contourf(x,y,water.astype(float),[.5,1.5],colors=['#cae6e6'])
    ax.contour(x,y,water.astype(float),[.5],colors=['#708581'],linewidths=.85)
    tracks=data[kind]
    for j in np.where(tracks.any(axis=1))[0]:
        ax.plot(x[j],np.where(tracks[j],y[j],np.nan),lw=1.25,color='#235775')
    for i,key in enumerate(['first','second','third'][:n]):
        p=data[key]
        col=['#e24118','#7528a0','#176747'][i]
        ax.plot(*p.T,color='white',lw=4)
        ax.plot(*p.T,color=col,lw=2.5)
        ax.scatter(*p[0],s=44,color=col,edgecolor='white',zorder=5)
        for j in range(60,len(p)-10,300):
            ax.annotate('',p[j+10],p[j],arrowprops={'arrowstyle':'-|>','color':col,'mutation_scale':16})
def page(pdf,case):
    data=np.load(here/(case+'_paths.npz'))
    fig=plt.figure(figsize=(15,11.7))
    fig.text(.045,.945,'Survey routes   /   '+('normal echoes' if case=='nominal' else 'weak echoes'),size=22,weight='bold')
    fig.text(.045,.904,'Blue lines show active grid segments. Orange marks the first revisit, purple the second and green the third. Transit and turns are omitted.',size=12)
    for j,(title,kind,n) in enumerate([('15 m reference grid','grid',0),('24 m starting grid','tracks',0),('24 m grid + one 800 m pass','tracks',1),('24 m grid + three revisits','tracks',3)]):
        route(fig.add_axes([.045+.473*(j%2),.485-.42*(j//2),.437,.377]),title,data,kind,n)
    fig.text(.045,.02,'Simulated paths on a synthetic lake. Straight passes may be split by land. Revisit distances are measured along each colored path.',size=11)
    fig.savefig(here/('routes_'+case+'.png'),dpi=145)
    pdf.savefig(fig);plt.close(fig)
    fig=plt.figure(figsize=(15,11.7))
    fig.text(.045,.945,'One-foot contours   /   '+('normal echoes' if case=='nominal' else 'weak echoes'),size=22,weight='bold')
    fig.text(.045,.904,'Depth in feet   •   Labels every 5 ft   •   Gray marks missing measurements   •   Land is beige   •   All four maps use 1.5 m display smoothing',size=12)
    for j,(name,z) in enumerate([('Known lake bed',Z),('15 m reference',data['baseline']),('24 m starting grid',data['initial']),('24 m + one revisit',data['single'])]):
        chart(fig.add_axes([.045+.473*(j%2),.495-.41*(j//2),.437,.372]),z,name)
    fig.colorbar(ScalarMappable(norm,cmap=palette),cax=fig.add_axes([.045,.042,.91,.014]),orientation='horizontal',ticks=np.arange(0,25,2))
    fig.savefig(here/('contours_'+case+'.png'),dpi=155)
    pdf.savefig(fig);plt.close(fig)
    fig=plt.figure(figsize=(15,11.7))
    chart(fig.add_axes([.03,.08,.94,.846]),data['single' if case=='nominal' else 'triple'],'Adaptive survey    /    '+('one revisit, normal echoes' if case=='nominal' else 'three revisits, weak echoes')+'    /    1 ft contours',True)
    fig.colorbar(ScalarMappable(norm,cmap=palette),cax=fig.add_axes([.07,.045,.86,.014]),orientation='horizontal',ticks=np.arange(0,25,2))
    fig.savefig(here/('chart_'+case+'.png'),dpi=165)
    pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':
    with PdfPages(here/'atlas.pdf') as pdf:
        for case in ['nominal','weak']:page(pdf,case)
