from shallows import *
from scipy.ndimage import median_filter
def run2(task):
    case,i=task
    cal=np.load(out/'calibration.npz')['errors']
    valid=np.isfinite(cal).sum(axis=(0,1))>=30
    b=np.nanmedian(cal[:,:,valid],axis=(0,1))
    curve=gaussian_filter1d(np.interp(np.arange(cal.shape[-1]),np.flatnonzero(valid),b).clip(-.12,.12),1.25)
    assert np.isfinite(curve).all()
    bank=np.load(root/(case+'.npz'))['errors']
    # Process the same starting plan, including the original selected arc.
    raw=base(bank,i,24)
    p=choose(raw,800)[1]
    st=base(bank-curve,i,24)
    settings=dict(floor=.30,angle=2.,residual=empirical)
    mode=add(st,p,bank-curve,np.random.default_rng(823+i),**settings)
    data={'software':fill(mode[0]),'range_only':mode[0]}
    a=mode
    for j in range(2):
        path=loops()[f'loop7-{j}']
        a=add(a,path,bank-curve,np.random.default_rng(2600+31*i+j),**settings)
    data['both']=a[0]; data['both_fit']=fill(a[0])
    data['minus']=fill(a[0],-.5);data['plus']=fill(a[0],.5)
    # Optional second set of cross-track strips to reduce the effect of
    # constant position and heave offsets on a nearly flat bed.
    extra=base(bank-curve,(i+4)%8,24)
    def merge(a,b):
        d,w=a[:2]; f,u=b[:2]
        return np.where(w+u>0,(w*np.nan_to_num(d)+u*np.nan_to_num(f))/(w+u).clip(1e-8),np.nan)
    data['twogrids']=fill(merge(a,extra))
    if i==0:
        np.savez_compressed(out/('cal_'+case+'.npz'),**data,curve=curve)
    return [[case,i,key,*grade(z)] for key,z in data.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open(out/'cal.csv','w') as f:
        w=csv.writer(f);w.writerow('signal seed mode recall precision ft2 ft3 ft4 fill med_cm p95_cm'.split())
        for rows in pool.map(run2,[(case,i) for case in ('nominal','weak') for i in range(8)]):
            w.writerows(rows); f.flush()
