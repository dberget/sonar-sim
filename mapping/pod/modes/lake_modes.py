"""Paired replay through unchanged adaptive survey and shallow-water code."""
from pathlib import Path
import sys,csv
folder=Path(__file__).resolve().parent
shallow=folder.parent/'lake/adaptive/shallow'
sys.path.insert(0,str(shallow))
from shallows import *
def replay(pair):
    n,i=pair
    bank=np.load(root/'nominal.npz' if n==1 else folder/f'bank{n}.npz')['errors']
    old=np.load(root/'nominal.npz')['errors']
    curve=np.load(shallow/'cal_nominal.npz')['curve']
    p=choose(base(old,i,24),800)[1]
    settings=dict(floor=.30,angle=2.,residual=empirical)
    a=add(base(bank-curve,i,24),p,bank-curve,np.random.default_rng(823+i),**settings)
    for j in range(2):
        a=add(a,loops()[f'loop7-{j}'],bank-curve,np.random.default_rng(2600+31*i+j),**settings)
    z=a[0]
    if i==0:
        np.savez_compressed(folder/f'example{n}.npz',depth=z)
        if n==1: assert np.allclose(z,np.load(shallow/'cal_nominal.npz')['both'],equal_nan=True)
    return [n,i,*grade(z),*grade(fill(z))]
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool, open(folder/'mapping.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['segments','seed']+[p+k for p in ('','fit_') for k in 'recall precision ft2 ft3 ft4 fill med_cm p95_cm'.split()])
        w.writerows(pool.map(replay,[(n,i) for n in [1,2,4] for i in range(8)]))
