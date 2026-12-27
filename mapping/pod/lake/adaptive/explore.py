from routes import *
from concurrent.futures import ProcessPoolExecutor
def go(i):
    bank=np.load(root/'nominal.npz')['errors']
    st=base(bank,i,24)
    out=[metrics(base(bank,i,15)),metrics(st)]
    for name,p in loops().items():
        if not name.endswith('-0'):continue
        out.append(metrics(add(st,p,bank,np.random.default_rng(823+i))))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: a=np.array(list(pool.map(go,range(8))))
    for k,name in enumerate(['15','24']+[n for n in loops() if n.endswith('-0')]):
        print(name,np.round(a[:,k].mean(0),2),np.round(a[:,k,1]-a[:,0,1],2))
