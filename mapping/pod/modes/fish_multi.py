"""Pool independent range gates. Common angular support, different echo per gate."""
from fish_check import *
lags=np.arange(-4,5)
def body(seed):
    rng=np.random.default_rng(30000+seed)
    p,s=fish3d.make(rng.uniform(.20,.32),np.deg2rad(rng.uniform(-40,40)),np.deg2rad(rng.uniform(-10,10)),30000+seed,n=16000,kind='bass',view=(0.,-np.sqrt(.75),-.5))
    x,y,z=p.numpy().T
    dr=np.sqrt((R*np.sqrt(.75)+y)**2+(R*.5+z)**2+x*x)-R
    bins=np.rint(np.rad2deg(np.arcsin(x/(R+dr)))*100).astype(int)+65
    h=s.numpy()*np.exp(-4j*np.pi*450000/c*dr)
    arr=[]
    for b in lags:
        v=h*np.sinc(2*dr*60000/c-b)
        arr.append((np.bincount(bins,v.real,minlength=131)+1j*np.bincount(bins,v.imag,minlength=131))[:131])
    return np.array(arr)
def pair(n,x,snr,scale,seed=3100):
    rng=np.random.default_rng(seed+n)
    def response(a):
        return manifold(n,R,a)[:,4,:]*manifold(1,R,a)[:,4,:]
    A=response(angles);A/=np.linalg.norm(A,axis=1,keepdims=True)
    y=(x@response(fine))/scale
    g=10**(rng.normal(0,.25,(len(y),6,n))/20)*np.exp(1j*np.deg2rad(rng.normal(0,2,(len(y),6,n))))
    y*=g.mean(1)[:,None,:]
    y+=(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))/np.sqrt(2)*10**(-snr/20)
    gram=A.conj()@A.T
    i,j=np.triu_indices(len(angles),10)
    idx=abs(gram[i,j])<.995
    i,j=i[idx],j[idx];corr=gram[i,j]
    b=A.conj()@y.transpose(1,2,0)
    P=abs(b)**2
    q=sum(P[k,i]+abs(b[k,j]-corr.conj()[:,None]*b[k,i])**2/(1-abs(corr[:,None])**2) for k in range(len(lags)))
    # Require 0.5 degrees between objects. Use power-dependent model error.
    energy=(abs(y)**2).sum((1,2))
    m=P.sum(0).max(0)
    delta=(q.max(0)-m)/(.015*energy+9*n*10**(-snr/10))
    detect=delta>np.quantile(delta[:K],.97)
    sel=q.argmax(0)
    return detect,np.stack([angles[i[sel]],angles[j[sel]]],axis=1)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool: bank=np.stack(list(pool.map(body,range(4*K),chunksize=20)))
    assert np.allclose(bank[:,4],np.load(out/'fish.npy'))
    scale=np.median(abs(bank[:,4].sum(1)))
    rng=np.random.default_rng(330)
    mid=np.r_[rng.uniform(-.8,.8,2*K),rng.uniform(-.16,.16,K)]
    gap=np.degrees(2*np.arcsin(.3556/(2*R)))
    targets=mid[2*K:,None]+np.array([-gap/2,gap/2])
    x=np.zeros((3*K,9,len(fine)),complex)
    for j,a in enumerate(np.r_[mid[:2*K],targets[:,0],targets[:,1]]):
        idx=round(a*100)+200-65
        x[j if j<3*K else j-K,:,idx:idx+131]+=bank[j]*np.exp(2j*np.pi*rng.random())
    with open(out/'multi.csv','w') as f:
        w=csv.writer(f);w.writerow('sections snr pair_pct false_pct'.split())
        for n in [3,4,5,6,8,10,12]:
            for snr in [25,35]:
                det,hat=pair(n,x,snr,scale)
                ok=np.max(abs(hat[2*K:]-targets),axis=1)<gap*.25
                w.writerow([n,snr,100*np.mean(ok&det[2*K:]),100*np.mean(det[K:2*K])])
