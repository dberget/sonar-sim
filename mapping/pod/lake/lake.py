"""Survey planning experiment. Metres and radians, half-metre cell centres."""
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from itertools import combinations
root=Path(__file__).resolve().parent
cell=.5
y,x=np.mgrid[.25:240:.5,.25:360:.5]
def bed():
    u,v=(x-180)/141,(y-120)/86
    a=np.arctan2(v,u)
    lake=np.hypot(u,v)<1+.084*np.sin(5*a)+.13*np.cos(3*a+.4)+.043*np.sin(9*a)
    # Peninsula and an island, both acoustically opaque.
    lake &= ((x-108)/12)**2+((y-124)/8)**2>1
    lake &= ((x-245)/15)**2+((y-200)/35)**2>1
    shore=distance_transform_edt(lake)*cell
    def bump(xx,yy,rx,ry):
        return np.exp(-.5*(((x-xx)/rx)**2+((y-yy)/ry)**2))
    z=4.15+2.5*bump(207,97,38,30)+1.2*bump(88,77,27,16)
    z-=2.8*bump(180,135,20,10)+1.5*bump(240,104,10,14)
    z+=.58*np.tanh((x-158+.28*(y-125))/3)+.22*np.sin(.09*x+.06*y)
    z+=.15*gaussian_filter(np.random.default_rng(7).normal(size=z.shape),5)*14
    return lake,z*(1-np.exp(-shore/10)),shore
water,Z,shore=bed()
ny,nx=Z.shape
def strip(bank,rng):
    # Sample contiguous 30 m strips, alternating fore/aft flips.
    tiles=bank[rng.integers(0,len(bank),size=nx//60+1)].copy()
    flip=rng.random(len(tiles))<.5
    tiles[flip]=tiles[flip,::-1]
    start=rng.integers(60)
    return tiles.reshape(-1,48)[start:start+nx].T
def acquire(bank,step,seed,center=True):
    rng=np.random.default_rng(4350+seed)
    phase=(seed+.5)/8
    lines=np.arange(int(phase*step*2),ny,int(step*2))
    lines=lines[(Z[lines]>=1.2).any(axis=1)]
    h=50
    scans=[]; tracks=np.zeros_like(water)
    mount=np.deg2rad(1.)
    for j,l in enumerate(lines):
        path=(Z[l]>=1.2)&(shore[l]>=3)
        tracks[l]=path
        # Position and vertical registration errors are constant per transect.
        dx,dy=rng.normal(0,.15,2)
        dz=rng.normal(0,.02)
        bias=mount+np.deg2rad(rng.normal(0,.3))
        r=np.arange(-h,h+1)
        ids=l+r
        valid=(ids>=0)&(ids<ny)
        ids=ids.clip(0,ny-1)
        truth=map_coordinates(Z,[ids[:,None]+dy/cell+np.zeros((1,nx)),np.arange(nx)[None,:]+dx/cell+np.zeros((len(ids),1))],order=1)
        lever=r*cell*(-1)**j
        est=np.full_like(truth,np.nan)
        for sign in [-1,1]:
            ii=h+sign*np.arange(1,h+1)
            # Start at 1.5 m. Block rays behind rising bottom, islands and land.
            dep=truth[ii]
            slope=(dep-.213)/(np.arange(1,h+1)[:,None]*cell)
            seen=(slope<=np.minimum.accumulate(slope,axis=0)+.01)&(slope>np.tan(np.deg2rad(4)))
            seen &= (dep>1)&valid[ii,None]&path
            residual=strip(bank,rng)
            # Half-cell offset relative to the empirical range bin edges.
            est[ii[2:]]=np.where(seen[2:],dep[2:]+residual,np.nan)
        down_noise=rng.normal(0,.035,nx)
        if center:
            est[h]=np.where(path,truth[h]+down_noise,np.nan)
        est+=dz+lever[:,None]*bias
        est[~water[ids]]=np.nan
        scans.append((l,lever,est))
    return scans,tracks
def fit(scans):
    # Pair differences cancel the unknown terrain. Fit roll per line, shrunk to a
    # common mount offset. No attitude truth or bathymetry enters this function.
    n=len(scans)
    ii,jj,u,v,d=[],[],[],[],[]
    for (i,(a,x1,z1)),(j,(b,x2,z2)) in combinations(enumerate(scans),2):
        k=b-a
        if k>100: continue
        diff=z1[k:]-z2[:-k]
        row,col=np.where(np.isfinite(diff))
        if not len(row):continue
        ii.append(np.full(len(row),i));jj.append(np.full(len(row),j))
        u.append(x1[k:][row]);v.append(-x2[:-k][row]);d.append(diff[row,col])
    if not ii: return np.zeros(n),np.nan,0
    i,j,u,v,d=map(np.concatenate,(ii,jj,u,v,d))
    # Smooth Huber-like weighting with an 8 cm residual scale.
    beta=np.zeros(n)
    bc=lambda idx,val:np.bincount(idx,weights=val,minlength=n)
    for _ in range(8):
        w=1/np.hypot(1,(d-u*beta[i]-v*beta[j])/.08)
        H=np.diag(bc(i,w*u*u)+bc(j,w*v*v))
        cross=np.bincount(i*n+j,weights=w*u*v,minlength=n*n).reshape(n,n)
        H+=cross+cross.T
        H+=20000*(np.eye(n)-np.ones((n,n))/n)
        beta=np.linalg.solve(H+np.eye(n)*.001,bc(i,w*u*d)+bc(j,w*v*d))
    return beta,np.rad2deg(np.mean(beta)),len(d)
def fuse(scans,beta):
    accum=np.zeros_like(Z); denom=np.zeros_like(Z)
    for b,(l,lever,z) in zip(beta,scans):
        start=max(l-50,0); end=min(l+51,ny)
        take=slice(start-l+50,end-l+50)
        val=z[take]-b*lever[take,None]
        w=1/(1+(lever[take,None]/10)**2)
        accum[start:end]+=np.nan_to_num(val)*w
        denom[start:end]+=np.isfinite(val)*w
    return np.divide(accum,denom,out=np.full_like(Z,np.nan),where=denom>0)
def score(est,mask):
    e=np.abs(est[mask]-Z[mask])
    return [np.isfinite(e).mean()*100,(e<=.2).mean()*100,*np.nanpercentile(e,[50,90])*100]
def test(args):
    cond,step,seed=args
    bank=np.load(root/('weak.npz' if cond=='weak' else 'nominal.npz'))['errors']
    scans,tracks=acquire(bank,step,seed,cond!='side')
    beta,angle,pairs=fit(scans)
    after=fuse(scans,beta)
    before=fuse(scans,np.zeros(len(scans)))
    if cond=='normal' and seed==0 and step in [15,17,20,24,25,30,40]:
        np.savez_compressed(root/f'map{step}.npz',depth=after,raw=before,tracks=tracks)
    return [cond,step,seed,len(scans),tracks.sum()*cell,angle,pairs,*score(after,water),*score(after,Z>=1.2),*score(before,water)]
if __name__=='__main__':
    import csv,sys
    from concurrent.futures import ProcessPoolExecutor
    spacings=[10,12,14,15,15.5,16,16.5,17,17.5,18,18.5,19,20,21,22,23,24,24.5,25,25.5,26,27,28,29,30,31,32,33,34,35,36,38,40,42,45,48,50]
    for cond in sys.argv[1:]:
        import os; temp=root/f'.{cond}.{os.getpid()}.tmp'
        with ProcessPoolExecutor(4) as pool, open(temp,'w') as f:
            w=csv.writer(f)
            w.writerow(['case','spacing','run','lines','metres','angle','pairs']+[p+k for p in ('','deep_','raw_') for k in ('filled','good','median','p90')])
            w.writerows(pool.map(test,[(cond,s,i) for s in spacings for i in range(8)]))
        temp.replace(root/(cond+'.csv'))
        print(cond,flush=True)
