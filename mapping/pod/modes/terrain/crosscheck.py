from regrid import *
def corrected(pair):
    n,i=pair
    old=np.load(root/'nominal.npz')['errors']
    bank=np.load(home/f'rows{n}.npz')['errors'] if n<6 else old
    # Out-of-fold range calibration. Three independent bottom strips train each half.
    fixed=bank.copy()
    for j in (0,1):
        train=bank[1-j::2]
        valid=np.isfinite(train).sum((0,1))>=30
        bias=np.nanmedian(train[:,:,valid],axis=(0,1))
        curve=gaussian_filter1d(np.interp(np.arange(48),np.flatnonzero(valid),bias).clip(-.12,.12),1.25)
        fixed[j::2]-=curve
    p=choose(base(old,i,24),800)[1]
    args=dict(floor=.30,angle=2.,residual=empirical)
    st=base(fixed,i,24)
    a=add(st,p,fixed,np.random.default_rng(823+i),**args)
    for j in range(2):
        a=add(a,loops()[f'loop7-{j}'],fixed,np.random.default_rng(2600+31*i+j),**args)
    z=a[0]
    return [n,i,*grade(z),*grade(fill(z))]
if __name__=='__main__':
    import time
    with ProcessPoolExecutor(2) as pool,open(home/'crosscheck.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['rows','seed']+[p+k for p in ('','fit_') for k in 'recall precision ft2 ft3 ft4 fill med_cm p95_cm'.split()])
        for n in (4,6,3,5):
            while n<6 and not (home/f'rows{n}.npz').exists():time.sleep(1)
            vals=list(pool.map(corrected,[(n,i) for i in range(8)]))
            w.writerows(vals);f.flush()
            print(n,np.round(np.mean(vals,axis=0),2),flush=True)
