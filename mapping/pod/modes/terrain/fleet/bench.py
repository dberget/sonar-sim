"""Offline driving comparison. All coordinates in half-metre cells unless marked."""
import os,sys,csv,time
from pathlib import Path
import numpy as np,contourpy
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
out=Path(__file__).resolve().parent
shallow=out.parents[2]/'lake/adaptive/shallow'
bank=np.load(out.parent/'rows5.npz')['errors']
for h in (0,1):
    train=np.load(out.parent/'rows5.npz')['errors'][1-h::2]
    ok=np.isfinite(train).sum((0,1))>=30
    bank[h::2]-=nd.gaussian_filter1d(np.interp(np.arange(48),np.where(ok)[0],np.nanmedian(train[:,:,ok],axis=(0,1))).clip(-.12,.12),1.25)
family=['Bowl','Long','Islands','Shallow','Bays','Steep','Shoals','Winding']
def largest(v):
    c,n=nd.label(v)
    if not n: raise ValueError('Empty mask')
    return c==1+np.bincount(c.ravel())[1:].argmax()
def bed(seed):
    g=np.random.default_rng(12451+seed)
    kind=family[seed%8]; u=g.uniform
    a=u(83,155); b=a*(u(.2,.34) if kind in ('Long','Winding') else u(.5,.82))
    y,x=np.mgrid[-int(2*b*1.7):int(2*b*1.7),-int(2*a*1.5):int(2*a*1.5)]*.5
    U=x/a;V=y/b
    if kind=='Winding':V=V-.64*np.sin(4.5*U+u(-1,1))
    ang=np.arctan2(V,U)
    jitter=.23 if kind=='Bays' else .05
    lake=np.hypot(U,V)<1+jitter*np.sin(5*ang+u(0,6))+.48*jitter*np.sin(9*ang+u(0,6))
    if kind=='Islands':
        for t in np.linspace(-.62,.62,4):
            lake &= ((x-t*a)/u(6,13))**2+((y-u(-.4,.4)*b)/u(5,12))**2>1
    lake=largest(lake)
    yy,xx=np.where(lake)
    sl=np.s_[max(0,yy.min()-4):yy.max()+5,max(0,xx.min()-4):xx.max()+5]
    lake=lake[sl];x=x[sl];y=y[sl]
    shore=nd.distance_transform_edt(lake)*.5
    offset=u(2.1,3.1) if kind=='Shallow' else u(6.5,9) if kind=='Steep' else u(3.6,6.5)
    d=offset+u(.15,.5)*np.sin(x/15+y/22)+.12*nd.gaussian_filter(g.standard_normal(x.shape),4)*13
    for k in range(10 if kind=='Shoals' else 5):
        cx,cy=u(-.7,.7)*a,u(-.65,.65)*b
        d+=u(-.64,.16)*offset*np.exp(-.5*((x-cx)**2/u(5,19)**2+(y-cy)**2/u(4,15)**2))
    if kind=='Steep':d+=1.1*np.tanh((x+y*.23)/2.6)
    # Two bank profiles and asymmetric shore gradients.
    slope=u(5,10) if kind!='Shallow' else u(8,14)
    q=shore/(slope*(1+.23*np.cos(x/23-y/13)))
    z=np.maximum(d,1.45)*(1-np.exp(-q**u(.85,1.28)))
    return kind,lake,shore,z
def pathlen(p):return .5*np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
def contours(z):
    a=contourpy.contour_generator(z=z,corner_mask=False)
    lines={}
    for k in range(1,1+int(np.nanmax(z)/.3048)):
        pts=[]
        for p in a.lines(.3048*k):
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            t=np.arange(.25,s[-1],.5)
            if t.size:pts.append(np.column_stack([np.interp(t,s,c) for c in p.T]))
        if pts:lines[k]=np.vstack(pts)
    return lines
def smooth(z):
    ok=np.isfinite(z)
    b=nd.gaussian_filter(np.where(ok,z,0.),3)/nd.gaussian_filter(ok.astype(float),3).clip(.000001)
    b[~ok]=np.nan
    return b
def ratio(src,dest):
    return 100*sum(np.isfinite(cKDTree(dest[k]).query(p,distance_upper_bound=2.000001)[0]).sum() for k,p in src.items() if k in dest)/sum(map(len,src.values()))
def parts(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def trial(seed,export=False,subset=None):
    kind,wet,shore,z=bed(seed)
    H,W=z.shape
    nav=largest((shore>=3)&(z>=1.2))
    truth=contours(smooth(np.where(wet,z,np.nan)))
    # Coarse 8-neighbor connector graph. Snap endpoints to connected 1 m nodes.
    coarse=largest(nav[::2,::2])
    coords=np.argwhere(coarse)
    tree=cKDTree(coords*2)
    start=coords[np.argmin(coords[:,1])]*2
    ii,jj=tree.query_pairs(2.829,output_type='ndarray').T
    graph=csr_matrix((np.linalg.norm(coords[ii]-coords[jj],axis=1),(ii,jj)),shape=(len(coords),)*2)
    @lru_cache(None)
    def connector(a,b):
        u,v=np.array(a),np.array(b)
        delta=np.linalg.norm(u-v)
        y,x=np.rint(np.linspace(u,v,int(delta)+2)).astype(int).T
        if nav[y,x].all():return .5*delta
        dist,idx=tree.query([u,v])
        return .5*dist.sum()+dijkstra(graph,directed=False,indices=idx[0])[idx[1]]
    phase=np.random.default_rng(33+seed).random()
    @lru_cache(None)
    def grid(step,axis):
        v=nav.T if axis else nav
        outp=[]
        for j,r in enumerate(range(int(phase*2*step),len(v),step*2)):
            segs=[]
            for a,b in parts(v[r]):
                if b-a<10:continue
                pts=np.stack([np.full(b-a,r),np.arange(a,b)],axis=1)
                segs.append(pts[:,::-1] if axis else pts)
            outp+=segs if not j%2 else [p[::-1] for p in segs[::-1]]
        return outp
    edge=nd.gaussian_filter(nd.distance_transform_edt(nav)*.5,4)
    @lru_cache(None)
    def loop(r):
        ret=[]
        for p in contourpy.contour_generator(z=edge).lines(r):
            if len(p)<12:continue
            p=p[:,::-1]
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            p=np.round(np.column_stack([np.interp(np.arange(0,s[-1],.9),s,c) for c in p.T])).astype(int)
            p=p[np.r_[True,np.any(np.diff(p,axis=0)!=0,axis=1)]]
            for a,b in parts(nav[tuple(p.T)]):
                if b-a>15:ret.append(p[a:b])
        return ret
    def length(p):
        if np.all(p[:,0]==p[0,0]) or np.all(p[:,1]==p[0,1]):return pathlen(p)
        return pathlen(nd.gaussian_filter1d(p.astype(float),1.6,axis=0,mode='nearest'))
    def travel(paths):
        here=start; legs=0; active=0
        for p in paths:
            if np.linalg.norm(p[-1]-p[0])<4:
                i=np.argmin(np.square(p-here).sum(axis=1));p=np.roll(p,-i,axis=0)
            legs+=connector(tuple(here),tuple(p[0]))
            active+=length(p);here=p[-1]
        legs+=connector(tuple(here),tuple(start))
        return active,legs,(active/1.5+legs/1.5+8*max(0,len(paths)-1))/60
    @lru_cache(None)
    def sample(key):
        typ,step,idx=key
        p=(loop(step) if typ==2 else grid(step,typ))[idx]
        rng=np.random.default_rng(5551+seed*100000+typ*10000+step*200+idx)
        if typ<2:
            perp=np.arange(-50,51)
            yy,xx=p.T
            yy=yy[None,:]+(perp[:,None] if typ==0 else 0)
            xx=xx[None,:]+(perp[:,None] if typ==1 else 0)
            yy,xx=np.broadcast_arrays(yy,xx)
            valid=(yy>=0)&(xx>=0)&(yy<H)&(xx<W)
            yy=yy.clip(0,H-1);xx=xx.clip(0,W-1)
            k=np.broadcast_to(np.arange(len(p)),yy.shape)
            r=np.broadcast_to(perp[:,None]*.5,yy.shape)
        else:
            lo=np.maximum(p.min(0)-51,0);hi=p.max(0)+52
            yy,xx=np.where(wet[lo[0]:hi[0],lo[1]:hi[1]])
            yy+=lo[0];xx+=lo[1]
            dist,k=cKDTree(p).query(np.column_stack((yy,xx)),distance_upper_bound=50.01)
            valid=np.isfinite(dist)
            yy,xx,k,r=[v[valid] for v in (yy,xx,k,.5*dist)]
            valid=np.ones(len(yy),bool)
        dh=rng.normal(0,.15,2)*2
        dep=nd.map_coordinates(z,[yy+dh[0],xx+dh[1]],order=1)
        ar=abs(r)
        slope=(dep-.213)/ar.clip(.01)
        seen=valid&(dep>.3)&(ar>=1.5)&(slope>.035)
        if typ!=2:
            for sgn in [-1,1]:
                side=50+sgn*np.arange(1,51)
                seen[side]&=slope[side]<=np.minimum.accumulate(slope[side],axis=0)+.01
        else:
            # Sample intermediate depths to check occlusion along curved paths.
            for frac in np.arange(1,13)/13:
                ay,ax=np.rint(p[k].T*(1-frac)+np.array([yy,xx])*frac).astype(int)
                seen&=(z[ay,ax]-.213)>=frac*ar*(slope-.01)
        valid &= wet[yy,xx]&((ar<=.35)|seen)
        yy,xx,k,r,dep=[v[valid] for v in (yy,xx,k,r,dep)]
        if typ==2:
            t=np.gradient(p,axis=0)[k]
            r*=np.where(t[:,0]*(xx-p[k,1])>t[:,1]*(yy-p[k,0]),1,-1)
        tiles=rng.integers(len(bank),size=(2,len(p)//60+1))
        err=bank[tiles[(r>0).astype(int),k//60],k%60,(np.rint(abs(r)*2).astype(int)-3).clip(0,47)].copy()
        down=abs(r)<=.35
        err[down]=rng.normal(0,.035,down.sum())
        # Residual roll after calibration. Screening model uses an identical error budget.
        val=dep+err+rng.normal(0,.02)+r*np.deg2rad(rng.normal(0,.10))
        w=1/(1+(r/10)**2)
        mask=np.isfinite(val)
        return (yy[mask]*W+xx[mask],val[mask]*w[mask],w[mask])
    def keys(mode,step):
        def G(t,s):return [(t,s,j) for j in range(len(loop(s) if t==2 else grid(s,t)))]
        if mode=='rings':return sum((G(2,r) for r in range(3,int(edge.max())+1,step)),[])
        if mode=='cross':return G(0,step)+G(1,step)
        t=int(mode.startswith('short'))
        return G(t,step)+(G(2,3) if '+' in mode else [])
    plans=[(m,d) for m in ('long','short','long+','short+') for d in (12,15,18,21,24,30)]+[('rings',d) for d in (12,15,18,21,24)]+[('cross',d) for d in (24,30,36)]
    res=[]
    for m,s in (subset or plans):
        kk=keys(m,s)
        if not kk:continue
        pp=[(loop(d) if t==2 else grid(d,t))[j] for t,d,j in kk]
        u,trans,minutes=travel(pp)
        values=np.zeros(z.size);den=values.copy()
        for key in kk:
            ix,zw,w=sample(key)
            values[ix]+=zw;den[ix]+=w
        est=np.divide(values,den,out=np.full_like(values,np.nan),where=den>0).reshape(z.shape)
        ok=np.isfinite(est)&(shore<=5)&(shore>=.5)&(est<3)
        weight=nd.gaussian_filter(ok.astype(float),4)
        rise=nd.gaussian_filter(np.where(ok,est/shore.clip(.1),0),4)/weight.clip(1e-8)
        fill=wet&~np.isfinite(est)&(shore<=4)&(weight>.03)&(nd.distance_transform_edt(~ok)<=8)
        fitted=np.where(fill,rise*shore,est)
        cs=contours(smooth(fitted))
        err=abs(est[wet]-z[wet])
        res.append([seed,kind,m,s,wet.sum()*.25,len(pp),u,trans,minutes,100*np.isfinite(err).mean(),100*(err<=.2).mean(),100*np.nanpercentile(err,95),ratio(truth,cs),ratio(cs,truth),100*fill.sum()/wet.sum()])
        if export:yield res[-1],pp,z,wet,est,fitted
    if not export:yield res
def run(seed):return next(trial(seed))
if __name__=='__main__':
    start=time.time()
    with ProcessPoolExecutor(6) as pool,open(out/'runs.csv','w') as f:
        w=csv.writer(f); w.writerow('seed family pattern spacing area legs active transfer minutes filled within20 p95cm recall precision inferred'.split())
        for j,r in enumerate(pool.map(run,range(int(sys.argv[1])))):
            w.writerows(r);f.flush()
            if j%6==0:print(j,len(r),round(time.time()-start,2),flush=True)
