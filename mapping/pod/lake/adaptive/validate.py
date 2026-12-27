from planner import *
from scipy.ndimage import distance_transform_edt
def smooth(z):
    ok=np.isfinite(z)&water
    a=gaussian_filter(np.where(ok,z,0.),3)/gaussian_filter(ok.astype(float),3).clip(.00001)
    a[~ok]=np.nan
    return a
def accuracy(z):
    valid=water&np.isfinite(z)
    e=np.abs(z[valid]-Z[valid])
    return [100*np.percentile(e,95),100*(e<=.1524).mean(),100*(e<=.1524).sum()/water.sum(),100*(z[valid]-Z[valid]>.3048).mean()]
def trial(task):
    case,i,rep=task
    bank=np.load(root/(case+'.npz'))['errors']
    # Hold initial grids fixed. Repeat the revisit noise and pose errors.
    st=base(bank,i,24)
    ref=base(bank,i,15)
    rng=np.random.default_rng(823+i+rep*731)
    name,p=choose(st,800)
    a=add(st,p,bank,rng)
    second,q=straight(a)
    b=add(a,q,bank,rng)
    third,u=straight(b)
    if third==second:
        u=choose(b,300)[1]
    extra=add(b,u,bank,rng)
    key,t=choose(a,250)
    c=add(a,t,bank,np.random.default_rng(2823+i+rep*731))
    if rep==0 and i==0:
        np.savez_compressed(here/(case+'_paths.npz'),first=p,second=q,third=u,triple=extra[0],arc=t,initial=st[0],single=a[0],two=b[0],curved=c[0],baseline=ref[0],tracks=st[3],grid=ref[3])
    return [[case,i,rep,route,s[3].sum()*.5+extra,*metrics(s),*accuracy(s[0])] for route,s,extra in [('15',ref,0),('24',st,0),('one',a,length(p)),('line',b,length(p)+length(q)),('arc',c,length(p)+length(t)),('three',extra,length(p)+length(q)+length(u))]]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open(here/'check.csv','w') as f:
        w=csv.writer(f)
        w.writerow('case seed rep route distance filled good med p90 deepfill deepgood deepmed deepp90 p95 half_foot half_all overdeep_ft'.split())
        for r in pool.map(trial,[(c,i,rep) for c in ['nominal','weak'] for i in range(8) for rep in range(3)]):w.writerows(r)
