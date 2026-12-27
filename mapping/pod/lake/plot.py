from stats import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import sys
ink='#133544'; green='#087c70'; coral='#bf5331'; grey='#4b6470'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aadb1'})
depth=LinearSegmentedColormap.from_list('depth',['#fff1ae','#91dec5','#29adae','#127396','#163e69','#181b3a'])
err=LinearSegmentedColormap.from_list('error',['#164e51','#60c8ad','#f9e6a1','#ed874b','#8a2540'])
def draw(ax,z,title,errors=False,tracks=None):
    cmap=err if errors else depth
    rgba=cmap(np.nan_to_num(z)/(40 if errors else 7.3))
    rgba[~np.isfinite(z)]=[.68,.70,.74,1]
    rgba[~water]=[.955,.952,.929,1]
    m=ax.imshow(rgba,origin='lower',extent=[0,360,0,240],interpolation='nearest')
    if tracks is not None:
        for row in np.where(tracks.any(axis=1))[0]:
            ax.plot(x[row],np.where(tracks[row],y[row],np.nan),color='white',lw=.9,alpha=.86)
    ax.set(xlim=(26,358),ylim=(9,229),xticks=[],yticks=[])
    ax.set_title(title,loc='left',fontweight='bold',fontsize=13,pad=7)
    ax.spines[:].set_visible(False)
    ax.plot([40,90],[20,20],color=ink,lw=2)
    ax.text(65,24,'50 m',fontsize=9,ha='center')
def bar(fig,bounds,cmap,limit,ticks,title):
    b=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,limit),cmap=cmap),cax=fig.add_axes(bounds),orientation='horizontal')
    b.set_ticks(ticks)
    b.ax.set_title(title,fontsize=10,loc='left')
def report(step):
    a=read('normal')
    s=a[(a['spacing']==step)&(a['run']==0)][0]
    m=np.load(root/f'map{step}.npz')
    fig=plt.figure(figsize=(13,10.8))
    fig.text(.05,.95,f'Lake survey   /   {step} m between passes',fontsize=23,weight='bold')
    fig.text(.05,.91,f'3.81 ha synthetic lake    •    {s["lines"]} survey lines    •    0.5 m cells    •    Gray marks missing soundings    •    White lines show boat tracks',fontsize=12)
    for j,(z,title) in enumerate([(Z,'Known bed and survey tracks'),(m['depth'],'Depth from overlapping passes'),(100*abs(m['raw']-Z),'Depth error before calibration'),(100*abs(m['depth']-Z),'Depth error after calibration')]):
        draw(fig.add_axes([.05+(j%2)*.464,.527-(j//2)*.391,.44,.353]),z,title,j>1,m['tracks'] if j==0 else None)
    bar(fig,[.05,.075,.435,.013],depth,7.3,list(range(8)),'Depth (m)')
    bar(fig,[.516,.075,.435,.013],err,40,[0,5,10,15,20,25,30,35,40],'Absolute error (cm)   /   colors saturate at 40 cm')
    fig.text(.05,.012,f'One starting position  •  Estimated offset {s["angle"]:.2f}° with 1° injected  •  Whole lake within 20 cm improved from {s["raw_good"]:.1f}% to {s["good"]:.1f}%  •  No interpolation',fontsize=11)
    fig.savefig(root/f'lake{step}.png',dpi=165)
if __name__=='__main__':report(int(sys.argv[1]))
