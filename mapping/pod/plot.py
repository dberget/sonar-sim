from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
root=Path(__file__).resolve().parent
d=np.load(root/'example.npz')
truth,error=d['truth'],d['error']
ink='#15343c'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b0c1c5'})
fig=plt.figure(figsize=(14,8.6),facecolor='white')
fig.text(.052,.936,'Transom survey   /   one side of a 30 m pass',size=22,weight='bold')
fig.text(.052,.89,'Simulated 4 m lake    •    1.5 m/s    •    6.67 pings/s per side    •    0.5 m cells    •    Gray cells have fewer than 3 returns',size=12)
cmap=LinearSegmentedColormap.from_list('bed',['#ffda89','#50baad','#217d8b','#173359'])
for j,(a,title) in enumerate([(truth,'Lake bed'),(truth+error,'Mapped depth'),(abs(error)*100,'Absolute error')]):
    ax=fig.add_axes([.055+j*.32,.488,.264,.298])
    ax.set_title(title,weight='bold',loc='left',pad=10)
    ax.set_facecolor('#dce2e4')
    im=ax.imshow(a.T,origin='lower',extent=[0,30,1,25],aspect='auto',interpolation='nearest',cmap=cmap if j<2 else 'inferno',vmin=3.3 if j<2 else 0,vmax=4.4 if j<2 else 30)
    if j==0: ax.set_ylabel('Across track (m)')
    ax.set_yticks([1,5,10,15,20,25])
    ax.set_xlabel('Along track (m)')
    bar=fig.colorbar(im,cax=fig.add_axes([.326+j*.32,.488,.009,.298]),extend='both' if j<2 else 'max')
    bar.ax.set_title('m' if j<2 else 'cm',size=10)
fig.text(.055,.369,'All six lakes   /   share of grid cells mapped within 20 cm of the lake bed',size=15,weight='bold')
ax=fig.add_axes([.055,.093,.645,.235])
for i,(name,label,col) in enumerate([('aligned','0.1° roll uncertainty','#008174'),('nominal','0.3° roll uncertainty','#173359'),('weak','0.3° with weak echoes','#a07844'),('shim','0.3° plus 1° bias','#c44731')]):
    bands=json.loads((root/(name+'.json')).read_text())['bands']
    labels=list(bands)[1:]
    y=[bands[k]['within_20cm_pct'] for k in labels]
    ax.bar(np.arange(5)+(i-1.5)*.19,y,.18,label=label,color=col)
ax.set_xticks(np.arange(5),[x.replace('-','–')+' m' for x in labels])
ax.set_yticks([0,25,50,75,100],[str(n)+'%' for n in (0,25,50,75,100)])
ax.set_axisbelow(True)
ax.grid(axis='y',color='#dfe6e5')
ax.legend(frameon=False,loc='center left',bbox_to_anchor=(1.035,.5))
fig.text(.055,.022,'Top row shows seed 200 with nominal calibration. Missing cells count against the percentages below. The central metre is outside the test.',size=10)
fig.savefig(root/'survey.png',dpi=160)
