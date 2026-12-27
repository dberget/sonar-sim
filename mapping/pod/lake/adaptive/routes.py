"""Adaptive sonar survey, local coordinates in metres."""
from pathlib import Path
import sys,contourpy
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from lake import *
from functools import lru_cache
points=np.stack((x,y),axis=-1)
def base(bank,seed,step):
    scans,tracks=acquire(bank,step,seed)
    beta,angle,_=fit(scans)
    d=fuse(scans,beta)
    den=np.zeros_like(d); sq=den.copy()
    for b,(l,lever,z) in zip(beta,scans):
        rows=l+np.arange(-50,51)
        valid=(rows>=0)&(rows<ny)
        ix=rows[valid]
        w=np.isfinite(z[valid])/(1+(lever[valid,None]/10)**2)
        den[ix]+=w
        sq[ix]+=w*np.nan_to_num(z[valid]-b*lever[valid,None]-d[ix])**2
    return d,den,sq,tracks,angle
def length(path):
    return np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
def sample(path):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    return np.column_stack([np.interp(np.linspace(0,s[-1],int(np.ceil(s[-1]/.5))+1),s,c) for c in path.T])
@lru_cache(None)
def loops():
    gen=contourpy.contour_generator(z=gaussian_filter(shore,7),x=x[0],y=y[:,0])
    out={}
    for r in (7,9,11,13,14,15,16,20):
        for i,p in enumerate(sorted(gen.lines(r),key=length,reverse=True)):
            out[f'loop{r}-{i}']=sample(p)
    return out
def paths():
    out=loops().copy()
    # Each uninterrupted straight segment is a separate candidate.
    for trans in (False,True):
        axes=points.transpose(1,0,2) if trans else points
        mask=(shore.T if trans else shore)>=7
        for j in range(0,len(mask),4):
            for a,b in np.flatnonzero(np.diff(np.r_[False,mask[j],False])).reshape(-1,2):
                if b-a>=70:
                    out[f'{"V" if trans else "H"}{j}-{a}']=axes[j,a:b]
    return out
def pixels(p):
    return tuple((p[:,::-1]*2).astype(int).T)
def footprint(path):
    # Rasterize one nearest cross-section per cell. Reject spill past endpoints.
    lo,hi=np.floor((path.min(0)-26)*2).astype(int).clip(0),np.ceil((path.max(0)+26)*2).astype(int)
    sy,sx=slice(lo[1],hi[1]),slice(lo[0],hi[0])
    rr,cc=np.where(water[sy,sx]); rr+=lo[1]; cc+=lo[0]
    q=points[rr,cc]
    dist,k=cKDTree(path).query(q,distance_upper_bound=25.01)
    good=dist<=25
    if length(path[[0,-1]])>1:
        good &= ((k!=0)|((q-path[0])@(path[1]-path[0])>=-.1))
        good &= ((k!=len(path)-1)|((q-path[-1])@(path[-1]-path[-2])>=-.1))
    rr,cc,k,dist=[v[good] for v in (rr,cc,k,dist)]
    t=np.gradient(path,axis=0)[k]; v=points[rr,cc]-path[k]
    signed=dist*np.where(t[:,0]*v[:,1]>t[:,1]*v[:,0],1,-1)
    return rr,cc,k,signed
def measure(path,bank,rng,*,floor=1.,angle=4.,residual=None):
    rr,cc,k,signed=footprint(path)
    r=np.abs(signed)
    # Use the same down strip and two residual libraries as the grid experiment.
    delta=rng.normal(0,.15,2)
    targets=points[rr,cc]+delta
    origin=path[k]+delta
    def depths(p):
        return map_coordinates(Z,[(p[:,1]-.25)*2,(p[:,0]-.25)*2],order=1)
    dep=depths(targets)
    down=r<=.35
    slope=(dep-.213)/r.clip(.01)
    seen=(r>=1.5)&(dep>floor)&(slope>np.tan(np.deg2rad(angle)))
    # Half metre ray steps, excluding the target.
    for j in range(1,50):
        use=np.flatnonzero(seen&(r>j*.5+.24))
        if not len(use):break
        h=depths(origin[use]+(targets[use]-origin[use])*(j*.5/r[use,None]))
        seen[use]&=(slope[use]<=(h-.213)/(j*.5)+.01)
    noise=np.full_like(dep,np.nan)
    for side in (False,True):
        lib=np.vstack([strip(bank,rng).T for _ in range(len(path)//nx+1)])
        idx=seen&((signed>0)==side)
        noise[idx]=lib[k[idx],np.clip(np.rint(r[idx]*2).astype(int)-3,0,47)]
    if residual is not None:
        residual(noise,seen,dep,k,r,rng)
    noise[down]=rng.normal(0,.035,down.sum())
    obs=dep+noise+rng.normal(0,.02)+signed*np.deg2rad(1+rng.normal(0,.3))
    ok=np.isfinite(obs)
    return tuple(v[ok] for v in (rr,cc,signed,obs))
def add(state,path,bank,rng,**kwargs):
    d,den,sq,tracks,angle=state
    rr,cc,s,z=measure(path,bank,rng,**kwargs)
    prev=d[rr,cc]
    ok=np.isfinite(prev)
    u=s[ok]; diff=(z-prev)[ok]
    b=np.deg2rad(angle)
    for _ in range(8):
        w=1/np.hypot(1,(diff-u*b)/.08)
        b=(np.sum(w*diff*u)+20000*np.deg2rad(angle))/(np.sum(w*u*u)+20000)
    val=z-b*s
    wt=1/(1+(s/10)**2)
    old=den[rr,cc]
    d=d.copy();den=den.copy();sq=sq.copy()
    sq[rr,cc]+=old*wt/(old+wt)*np.nan_to_num(val-prev)**2
    d[rr,cc]=(np.nan_to_num(prev)*old+val*wt)/(old+wt)
    den[rr,cc]+=wt
    return d,den,sq,tracks,angle
def metrics(st):
    return np.r_[score(st[0],water),score(st[0],Z>=1.2)]
if __name__=='__main__':
    bank=np.load(root/'nominal.npz')['errors']
    st=base(bank,0,24)
    print(metrics(st))
    for name,p in loops().items():
        q=add(st,p,bank,np.random.default_rng(112))
        print(name,round(length(p)),np.round(metrics(q),2),flush=True)
