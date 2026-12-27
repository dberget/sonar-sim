from pathlib import Path
import sys,base64,io,json,zlib
from transfer import encode
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parents[1]/'lake/adaptive'))
from atlas import *
def b64(b):return base64.b64encode(b).decode()
grid,tiles=encode(5)
def render(show):
    z=grid['cm'].astype(float)/100
    z[grid['source']==0]=np.nan
    if not show:z[grid['source']==2]=np.nan
    z=smooth(z)/ft
    f=plt.figure(figsize=(12,8))
    a=f.add_axes([0,0,1,1])
    a.set(xlim=(0,360),ylim=(0,240))
    a.set_axis_off()
    f.patch.set_facecolor('#f3efe3')
    a.contourf(x,y,water.astype(float),[.5,1.5],colors=['#a9b5bb'])
    a.contourf(x,y,z,levels,cmap=palette,norm=norm,corner_mask=False)
    a.contour(x,y,water.astype(float),[.5],colors=['#797968'],linewidths=.8)
    for k in range(1,24):
        if np.nanmin(z)<k<np.nanmax(z):
            cs=a.contour(x,y,z,[k],corner_mask=False,colors=[ink if k<14 else 'white'],linewidths=1.2 if k%5==0 else .57,alpha=.8)
            if k%5==0:a.clabel(cs,fmt='%d',fontsize=14)
    b=io.BytesIO();f.savefig(b,format='png',dpi=135);plt.close(f)
    return b64(b.getvalue())
d=dict(images=[render(False),render(True)],grid=b64(grid.tobytes()),bytes=sum(map(len,tiles.values())))
(home/'survey.html').write_text((home/'phone.html.in').read_text().replace('MODEL_DATA',json.dumps(d,separators=(',',':'))))
