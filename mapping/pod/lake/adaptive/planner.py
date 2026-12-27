from routes import *
from concurrent.futures import ProcessPoolExecutor
import csv
@lru_cache(None)
def options():
    out={}
    for name,p in loops().items():
        if name.endswith('-1'):continue
        p=gaussian_filter1d(p[:-1],13,axis=0,mode='wrap')
        p=sample(np.vstack((p,p[0])))
        rr,cc,k,s=footprint(p)
        dist=np.abs(s)
        # Shallow strip along shore is rarely measurable. Limit projected
        # benefits of long rays and avoid the known near-field blind gap.
        response=np.interp(dist,[0,.35,.4,1.45,1.5,3,5,12,16,20,25],[1,1,0,0,.4,.92,1,1,.94,.72,.38])
        response*=np.clip((shore[rr,cc]-2)/2,0,1)*np.clip((shore[rr,cc]*.27-.21-.07*dist+.2)/.45,0,1)
        out[name]=p,rr,cc,k,response
    return out
def need(st):
    d,den,sq=st[:3]
    return np.where(den==0,1.,.008/(.2+den)+.3*np.minimum(1,sq/(.0225*den+.0001)))
def choose(st,budget):
    best=-1
    risk=need(st)
    for key,(p,rr,cc,k,response) in options().items():
        n=len(p)-1
        w=np.bincount(k%n,weights=risk[rr,cc]*response,minlength=n)
        c=np.r_[0,np.cumsum(np.tile(w,2))]
        size=min(n,1+int(budget*n/length(p)))
        vals=c[size:size+n]-c[:n]
        j=int(vals.argmax())
        if vals[j]>best:
            best=vals[j]; selected=key,p[np.arange(j,j+size+(size==n))%n]
    return selected
def straight(st):
    # Compare all uninterrupted E-W and N-S segments on a 2 m grid.
    from scipy.ndimage import convolve1d
    risk=need(st)*np.clip((shore-2)/2,0,1)
    t=np.abs(np.arange(-50,51)*.5)
    w=np.interp(t,[0,.35,.4,1.45,1.5,3,5,12,16,20,25],[1,1,0,0,.4,.92,1,1,.94,.72,.38])
    s=[convolve1d(risk,w,axis=a,mode='constant') for a in (0,1)]
    return max(((key,p) for key,p in paths().items() if key[0] in 'HV'),key=lambda pair:s[int(pair[0][0]=='V')][pixels(pair[1])].sum())
def run(task):
    case,seed=task
    bank=np.load(root/(case+'.npz'))['errors']
    st=base(bank,seed,24)
    ref=base(bank,seed,15)
    result=[]
    def save(name,route,p,state):
        dist=state[3].sum()*.5
        result.append([case,seed,name,route,length(p),dist+length(p),*metrics(state)])
        if seed==0 and case=='nominal':
            np.savez_compressed(here/(str(name)+'.npz'),p=p,z=state[0],tracks=state[3])
    for kind,s in [('ref',ref),('start',st)]:
        save(kind,'-',np.zeros((1,2)),s)
    for budget in ['line',500,600,650,700,725,750,775,800,900]:
        key,p=straight(st) if budget=='line' else choose(st,budget)
        assert (Z[pixels(p)]>=1.2).all() and (shore[pixels(p)]>=3).all()
        s=add(st,p,bank,np.random.default_rng(823+seed))
        save(budget,key,p,s)
    return result
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open(here/'scores.csv','w') as f:
        w=csv.writer(f)
        w.writerow('case seed budget route extra distance filled good med p90 deepfill deepgood deepmed deepp90'.split())
        for r in pool.map(run,[(c,i) for c in ['nominal','weak'] for i in range(8)]):w.writerows(r);f.flush()
