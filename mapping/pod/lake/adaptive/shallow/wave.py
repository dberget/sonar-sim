"""Short-range inclined-bank acoustic check, using the existing pod beamformer."""
from pathlib import Path
import sys,math,csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[2]))
from survey import L,m,torch,D,est
class Bank:
    w=[];b=[]
    def __init__(self,dist,grade,seed):
        self.dist,self.grade=dist,grade
        self.h=[(seed+100.,100.,1,1)]
    def surface_of_bottom(self,x,y):
        # A dry extension below the transducer's elevation has zero grazing.
        return (self.grade*(self.dist-y)).clamp(min=.01)
def run(arg):
    dist,grade,seed=arg
    lake=Bank(dist,grade,seed)
    g=L.G(seed)
    m.CFG.update(m.B,weeds=False,snr=300)
    ref=m.ping(L.Lake(seed,4.,'hump'),0.,0.,.213,0.,0.,.05,g)
    amp=(ref[:,int(28*L.FS/L.c):int(32*L.FS/L.c)].abs().square().quantile(.3)/.357).sqrt()
    data=[]
    for j in range(60):
        roll=.035*math.sin(j*.31)
        bz=.213+.05*math.sin(j*.23)
        z=m.ping(lake,j*.225,0.,bz,roll,0.,.05,g)
        z+=(amp*.1+z[:,600:].abs().square().mean().sqrt()*.03)*torch.randn(L.M,L.NR,dtype=m.Cx,generator=g)
        th,ok=est(z,('beam','delay',0))
        tilt=roll+.00157*torch.randn(1,generator=g,dtype=D).item()
        th-=tilt
        mid=L.STAVE.mean().item()/2
        r=L.TI/L.FS*L.c/2
        y=r*torch.cos(th)+mid*math.sin(tilt-m.TA)
        dep=bz+r*torch.sin(th)+mid*math.cos(tilt-m.TA)
        ok&=(th>math.radians(2))&(dep>.3)&(y<=dist)
        for ft in (2,3,4):
            pos=dist-ft*.3048/grade
            vs=dep[ok & ((y-pos).abs()<=.25)]
            data.append([dist,grade,seed,j,ft,len(vs),vs.median().item() if len(vs)>=3 else np.nan])
    return data
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool,open(out/'wave.csv','w') as f:
        w=csv.writer(f);w.writerow('offset grade seed ping feet returns depth'.split())
        for d in pool.map(run,[(dist,grade,800+i) for i,(dist,grade) in enumerate((d,g) for d in (6.5,8.5,11.,14.) for g in (.3,.42))]):
            w.writerows(d);f.flush()
