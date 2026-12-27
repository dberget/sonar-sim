"""Same-range single-ping location fitting. Idealized isolated point targets."""
from beam import *
import json
from concurrent.futures import ProcessPoolExecutor
rows=np.array(json.loads((out.parent.parent/'cg_layouts.json').read_text())['6x40.5'])*.001
rows-=rows.mean()
def dictionary(r,axis,layout,angles):
    # Complex voltage including Tx illumination. Six independently digitized
    # rows, constant total aperture and matched noise bandwidth.
    el=np.radians(angles if axis=='vertical' else angles*0)
    az=angles*0 if axis=='vertical' else angles
    fx=freq[None,:]/c
    tilt=np.sin(el)[:,None]
    tx=manifold(1,r,az)[:,:,0]*np.sinc(.0025*fx*tilt)*np.sinc(.0016*fx*tilt)
    fields={n:manifold(n,r,az) for n in set(layout)}
    d=np.concatenate([fields[n]*(tx*np.exp(2j*np.pi*fx*tilt*(h+.02775)))[:,:,None] for n,h in zip(layout,rows)],axis=2)
    return (d/np.sqrt(len(freq)*6)).reshape(len(angles),-1)
def run(task,K=500,seed=0,first=False):
    r,axis,name,layout,snr=task
    # Signal level of a broadside reflector after coherent processing, artificial
    # and held constant by range. Test controls and two-target trials disjoint.
    R=np.random.default_rng(2741+int(r*10)+seed)
    ports=sum(n if isinstance(n,int) else len(n) for n in layout)
    F=np.random.default_rng(61+ports+seed)

    limit,step=(1.15,.05) if axis=='along' else (5.,.2)
    angles=np.linspace(-limit,limit,int(round(2*limit/step))+1)
    A=dictionary(r,axis,layout,angles)
    A/=np.linalg.norm(A,axis=1,keepdims=True)
    gram=A.conj()@A.T
    i,j=np.triu_indices(len(A),4)
    keep=np.abs(gram[i,j])<.995
    i,j=i[keep],j[keep]
    corr=gram[i,j]
    def simulate(gap,weaker):
        # 0 trials have one target anywhere in the central 70% of the search.
        mid=R.uniform(-1,1,K)*(.7*limit if gap==0 else min(.16,limit-gap/2))
        truth=mid[:,None]+np.array([-gap/2,gap/2])
        amp=np.exp(2j*np.pi*R.random((K,2)))
        amp[:,1]*=0 if not gap else 10**(-weaker/20)
        y=sum(amp[:,k,None]*dictionary(r,axis,layout,truth[:,k]) for k in [0,1])
        g=10**(F.normal(0,.25,(K,ports))/20)*np.exp(1j*np.deg2rad(F.normal(0,2,(K,ports))))
        y*=np.tile(g,(1,len(freq)))
        y+=(F.normal(size=y.shape)+1j*F.normal(size=y.shape))/np.sqrt(2)*10**(-snr/20)
        b=A.conj()@y.T
        p=abs(b)**2
        best=angles[p.argmax(0)]
        # Maximum reduction in squared residual from fitting a second reflector.
        if len(i)==0:
            return np.zeros(K),np.zeros(K,bool),abs(best-mid)
        pair=p[i]+abs(b[j]-corr.conj()[:,None]*b[i])**2/(1-abs(corr[:,None])**2)
        k=pair.argmax(0)
        delta=pair.max(0)-p.max(0)
        hat=np.stack((angles[i[k]],angles[j[k]]),axis=1)
        ok=np.max(abs(truth-hat),axis=1)<gap*.25
        return delta,ok,abs(best-mid)
    cutoff=np.quantile(simulate(0,0)[0],.97)
    control,_,err=simulate(0,0)
    results=[]
    for metres in (.3556,.55,.75,1.):
        gap=np.rad2deg(2*np.arcsin(metres/(2*r)))
        if gap>limit*2-.32:continue
        for db in (0,6):
            delta,ok,_=simulate(gap,db)
            results.append([axis,name,r,snr,metres,db,100*np.mean(ok&(delta>cutoff)),100*np.mean(control>cutoff),np.percentile(err,90)])
        if first:break
    return results
layouts={'A':[1]*6,'B':[2]*6,'C':[4]*6,'D':[3]*6,'H1':[2,1,1,1,1,1],'H2':[2,1,1,1,1,2],'H3':[2,1,2,1,1,2],'H4':[2,2,1,1,2,2],'H5':[2,2,2,1,2,2]}
if __name__=='__main__':
    jobs=[(r,'along',name,pattern,snr) for snr in [25,35] for r in (15,20,30.48) for name,pattern in layouts.items()]
    jobs+=[(r,'vertical',name,layouts[name],snr) for snr in [25,35] for r in (10,15,20,30.48) for name in 'ABC']
    with ProcessPoolExecutor(2) as pool,open(out/'live.csv','w') as f:
        w=csv.writer(f);w.writerow('axis design range_m SNR_dB gap_m weaker_dB resolved_pct false_split_pct single_p90_deg'.split())
        for result in pool.map(run,jobs):
            w.writerows(result);f.flush()
