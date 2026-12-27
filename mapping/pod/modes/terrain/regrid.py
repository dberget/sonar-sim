"""Apply exactly the same track plan as the six-row survey, changing the strip bank."""
from pathlib import Path
import sys
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent))
from lake_modes import *
def test(pair):
    n,i=pair
    old=np.load(root/'nominal.npz')['errors']
    bank=np.load(home/f'rows{n}.npz')['errors'] if n<6 else old
    curve=np.load(shallow/'cal_nominal.npz')['curve']
    p=choose(base(old,i,24),800)[1]
    args=dict(floor=.30,angle=2.,residual=empirical)
    st=base(bank-curve,i,24)
    a=add(st,p,bank-curve,np.random.default_rng(823+i),**args)
    for j in range(2):
        a=add(a,loops()[f'loop7-{j}'],bank-curve,np.random.default_rng(2600+31*i+j),**args)
    z=a[0]
    if i==0:
        np.savez_compressed(home/f'depth{n}.npz',direct=z,fitted=fill(z),tracks=st[3],p=p)
        if n==6:assert np.allclose(z,np.load(shallow/'cal_nominal.npz')['both'],equal_nan=True)
    return [n,i,*grade(z),*grade(fill(z)),*score(z,water),*score(z,Z>=1.2)]
if __name__=='__main__':
    import time
    with ProcessPoolExecutor(2) as pool,open(home/'reduced.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['rows','seed']+[p+k for p in ('','fit_') for k in 'recall precision ft2 ft3 ft4 fill med_cm p95_cm'.split()]+[p+k for p in ('raw_','deep_') for k in 'fill good median p90'.split()])
        for n in (6,4,3,5):
            while n<6 and not (home/f'rows{n}.npz').exists(): time.sleep(1)
            vals=list(pool.map(test,[(n,i) for i in range(8)]))
            w.writerows(vals); f.flush()
            print(n,np.round(np.mean(vals,axis=0),2),flush=True)
