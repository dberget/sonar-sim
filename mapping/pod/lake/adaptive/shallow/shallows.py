from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from offsets import *
from wavestats import raw
def empirical(noise,seen,dep,k,r,rng):
    # Associate each ray with nearest available range and depth test bin.
    # Retain dropouts of the existing strip and add the measured bank error.
    mask=seen & (dep<1.37)&np.isfinite(noise)
    feet=np.clip(np.rint(dep[mask]/.3048),2,4)
    d=r[mask]+.3048*feet/.36
    bins=np.array([6.5,8.5,11.,14.])
    idx=np.argmin(abs(d[:,None]-bins[None,:]),axis=1)
    j=k[mask]
    off=rng.integers(0,120)
    error=np.zeros(len(j))
    for i,b in enumerate(bins):
        for ft in (2,3,4):
            hit=(idx==i)&(feet==ft)
            lib=raw['depth'][(raw['offset']==b)&(raw['feet']==ft)]-.3048*ft
            error[hit]=lib[(j[hit]+off)%len(lib)]
    noise[mask]=error
def fill(z,shift=0):
    # Assume a concurrent shoreline fix. Local fit of depth per metre from
    # shore, restricted to gaps within 4 m of a sounding and the shore.
    ok=np.isfinite(z)&(shore<=5)&(shore>=.5)&(z<3)
    d=(shore+shift).clip(.1)
    src=np.where(ok,z/d,0.)
    w=gaussian_filter(ok.astype(float),4)
    grade=gaussian_filter(src,4)/w.clip(1e-8)
    mask=water&~np.isfinite(z)&(shore<=4)&(w>.03)&(distance_transform_edt(~ok)*.5<=4)
    return np.where(mask,grade*d,z)
def grade(z):
    e=samples(z)
    v=calc(truth,e)
    w=calc(e,truth)
    score=lambda k:100*np.mean(calc({k:truth[k]},e)<=1)
    return [100*(v<=1).mean(),100*(w<=1).mean(),score(2),score(3),score(4),100*np.isfinite(z[water]).mean(),*np.nanpercentile(np.abs(z[water]-Z[water])*100,[50,95])]
def run(task):
    case,i=task
    bank=np.load(root/(case+'.npz'))['errors']
    st=base(bank,i,24)
    name,p=choose(st,800)
    add1=lambda **kw:add(st,p,bank,np.random.default_rng(823+i),**kw)
    prev=add1()
    opts=dict(floor=.30,angle=2.,residual=empirical)
    mode=add1(**opts)
    data={'before':prev[0],'mode':mode[0],'fit_only':fill(prev[0]),'mode_fit':fill(mode[0])}
    if i==0:
        assert np.allclose(prev[0],np.load(here/(case+'_paths.npz'))['single'],equal_nan=True)
    for radius in [7,9]:
        a=mode
        for j in range(2):
            path=loops()[f'loop{radius}-{j}']
            assert np.min(Z[pixels(path)])>=1.2
            a=add(a,path,bank,np.random.default_rng(2600+31*i+j),**opts)
            if j==0: data['outer'+str(radius)]=a[0]
        data['direct'+str(radius)]=a[0]
        data['fitted'+str(radius)]=fill(a[0])
        if radius==7:
            for shift in [-.5,.5]:
                data['shift'+str(shift)]=fill(a[0],shift)
    if i==0:
        np.savez_compressed(out/(case+'.npz'),**data,first=p)
    return [[case,i,key,*grade(z)] for key,z in data.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open(out/'results.csv','w') as f:
        w=csv.writer(f);w.writerow('signal seed mode recall precision ft2 ft3 ft4 fill med_cm p95_cm'.split())
        for rows in pool.map(run,[(case,i) for case in ('nominal','weak') for i in range(8)]):
            w.writerows(rows); f.flush()
