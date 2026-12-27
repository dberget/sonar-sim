from fish_multi import *
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool: bank=np.stack(list(pool.map(body,range(20000,20000+4*K),chunksize=20)))
    scale=np.median(abs(bank[:,4].sum(1)))
    with open(out/'heldout.csv','w') as f:
        w=csv.writer(f);w.writerow('trial sections snr pair_pct false_pct'.split())
        for mode in ('14in','mixed'):
            rng=np.random.default_rng(7013)
            mid=np.r_[rng.uniform(-.8,.8,2*K),rng.uniform(-.16,.16,K)]
            sep=rng.uniform(.25,.5,K) if mode=='mixed' else np.full(K,.3556)
            gap=np.degrees(2*np.arcsin(sep/(2*R)))
            targets=mid[2*K:,None]+gap[:,None]*np.array([-.5,.5])
            x=np.zeros((3*K,9,len(fine)),complex)
            for j,a in enumerate(np.r_[mid[:2*K],targets[:,0],targets[:,1]]):
                idx=round(a*100)+200-65
                x[j if j<3*K else j-K,:,idx:idx+131]+=bank[j]*np.exp(2j*np.pi*rng.random())
            for n in [3,4,5,6,8,12]:
                for snr in [25,35]:
                    det,hat=pair(n,x,snr,scale,seed=8213)
                    ok=np.max(abs(hat[2*K:]-targets),axis=1)<gap*.25
                    w.writerow([mode,n,snr,100*np.mean(ok&det[2*K:]),100*np.mean(det[K:2*K])]);f.flush()
