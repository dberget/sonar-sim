from live import *
import live
from beam import L,gap
# Ratios mark physical strip widths. Each row covers the same aperture.
def uneven(parts,r,a):
    if isinstance(parts,int):return manifold(parts,r,a)
    widths=np.array(parts)*(L-(len(parts)-1)*gap)
    ans=[]
    for k,w in enumerate(widths):
        center=-L/2+sum(widths[:k])+gap*k+w/2
        m=int(np.ceil(120*w/L))
        x=center+w*((np.arange(m)+.5)/m-.5)
        dr=np.sqrt(r*r+x*x-2*r*np.sin(np.radians(a[:,None]))*x)-r
        ans.append(np.stack([np.exp(-2j*np.pi*f/c*dr).mean(1) for f in freq],1)*np.sqrt(w/L))
    return np.stack(ans,2)
def count(layout):
    return sum(n if isinstance(n,int) else len(n) for n in layout)
def variants():
    designs=dict(layouts)
    for t in [.17,.23,.30,.40]:
        two=(t,1-t);triple=(t,1-2*t,t)
        for n in [2,4,6]:
            designs[f'pair{int(t*100)}-{n}']=[two,two[::-1]]*(n//2)+[1]*(6-n)
        for n in [2,3,4,5,6]:
            designs[f'tri{int(t*100)}-{n}']=[triple]*n+[1]*(6-n)
            designs[f'mix{int(t*100)}-{n}']=[triple]*n+[2]*(6-n)
    for j in range(1,6):
        designs['blend'+str(j)]=[3]*j+[2]*(6-j)
        designs['quad'+str(j)]=[4]*j+[1]*(6-j)
        designs['qmix'+str(j)]=[4]*j+[3]*(6-j)
    return designs
def job(a):
    name,layout,r,snr,N,seed=a
    live.manifold=uneven
    return run((r,'along',name,layout,snr),K=N,seed=seed,first=True)
if __name__=='__main__':
    d=variants()
    with ProcessPoolExecutor(2) as pool,open(out/'search.csv','w') as f:
        w=csv.writer(f);w.writerow('layout ports_per_side equal_pct weaker_pct false_pct'.split())
        for a in pool.map(job,[(name,p,20,25,500,0) for name,p in d.items()]):
            name=a[0][1]
            w.writerow([name,count(d[name]),a[0][6],a[1][6],a[0][7]]);f.flush()
