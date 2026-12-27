from results import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
ink='#143341';teal='#007667';gray='#465e69'
plt.rcParams.update({'text.color':ink,'font.size':11,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray})
palette=LinearSegmentedColormap.from_list('lake',['#fce9a3','#84d6c7','#1a92ac','#125686','#172a52'])
labels={'long':'Lengthwise','short':'Crosswise','long+':'Lengthwise + edge','short+':'Crosswise + edge','rings':'Shore rings','cross':'Crosshatch'}
def render(ax,wet,z,paths=None):
    grid=smooth(np.where(wet,z,np.nan))
    rgba=palette(np.nan_to_num(grid)/9)
    rgba[np.isnan(grid)]=[.72,.73,.75,1];rgba[~wet]=[.96,.95,.91,1]
    ax.imshow(rgba,origin='lower')
    ax.contour(wet.astype(float),levels=[.5],linewidths=.5,colors=['#426874'])
    if paths:
        for p in paths:
            curved=not(np.ptp(p[:,0])==0 or np.ptp(p[:,1])==0)
            ax.plot(p[:,1],p[:,0],lw=1.4 if curved else .94,color='#de4422' if curved else 'white')
    else:ax.contour(grid,levels=np.arange(1,10),colors=[ink],linewidths=.5,alpha=.65)
    ax.set_xticks([]);ax.set_yticks([]);ax.spines[:].set_visible(False)
def make():
    w=best(full)
    fig=plt.figure(figsize=(16,9.3))
    fig.text(.04,.931,'Eight lake shapes   /   survey tracks',size=24,weight='bold')
    fig.text(.04,.885,'Examples of fast qualifying routes. Transit is timed but omitted from the tracks. Each lake is scaled to its frame.',size=13,color=gray)
    with PdfPages(out/'routes.pdf') as pdf:
        for j,name in enumerate(family):
            v=w[w['family']==name]
            if not len(v):v=full[full['family']==name]
            v=np.sort(v,order='area')
            row=v[len(v)//2]
            m,s=row['pattern'],row['spacing']
            rec,pp,z,wet,est,fitted=next(trial(int(row['seed']),True,[(m,s)]))
            left=.04+.237*(j%4);top=.82-.39*(j//4)
            ax=fig.add_axes([left,top-.248,.219,.236])
            render(ax,wet,z,pp)
            fig.text(left,top,name,size=15,weight='bold')
            fig.text(left,top-.28,f'{labels[m]}   ·   {s} m',weight='bold',size=12,color=teal)
            fig.text(left,top-.309,f"{row['area']/10000:.1f} ha    /    {row['minutes']:.0f} min    /    {row['recall']:.1f}% recovered",size=10)
            f=plt.figure(figsize=(15,6.6))
            f.text(.04,.9,f"{name}    /    {labels[m]} at {s} m",size=22,weight='bold')
            f.text(.04,.829,f"Lake {row['seed']}    •    {row['area']/10000:.2f} ha    •    {row['active']:.0f} m surveying + {row['transfer']:.0f} m in transit    •    {row['minutes']:.1f} min including turn allowances",size=13)
            for k,(label,vv) in enumerate([('Known bed',z),('Active tracks',z),('Mapped bed with bank estimates',fitted)]):
                ax=f.add_axes([.04+k*.315,.194,.294,.51]);render(ax,wet,vv,pp if k==1 else None)
                f.text(.04+k*.315,.738,label,weight='bold',size=13)
            f.text(.04,.113,f"One-foot contour recovery {row['recall']:.1f}%    /    Precision {row['precision']:.1f}%    /    Direct coverage {row['filled']:.1f}%    /    Estimated banks {row['inferred']:.1f}%",size=13,weight='bold')
            f.text(.04,.052,'Displayed contours every metre. Yellow is shallow, blue is deep, gray is missing. The middle panel shows active tracks only. Synthetic terrain.',size=11)
            pdf.savefig(f);plt.close(f)
    fig.text(.04,.04,'White lines are straight survey legs. Orange lines follow the shoreline. Recovery counts true one-foot contour points with a mapped match within 1 m.',size=11)
    fig.savefig(out/'routes.png',dpi=155)
if __name__=='__main__':make()
