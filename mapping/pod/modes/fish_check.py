"""Stress-test the same single-bin point-pair fitter with distributed fish echoes."""
from live import *
import sys
sys.path.insert(0,str(out.parent.parent))
import fish3d,torch
torch.set_num_threads(1)
R=20.
K=500
angles=np.linspace(-1.15,1.15,47)
fine=np.arange(-200,201)/100
def scatter(seed):
    rng=np.random.default_rng(30000+seed)
    p,s=fish3d.make(rng.uniform(.20,.32),np.deg2rad(rng.uniform(-40,40)),np.deg2rad(rng.uniform(-10,10)),30000+seed,n=16000,kind='bass',view=(0.,-np.sqrt(.75),-.5))
    x,y,z=p.numpy().T
    dr=np.sqrt((R*np.sqrt(.75)+y)**2+(R*.5+z)**2+x*x)-R
    # Range gate integrated across the 60 kHz chirp. Preserve angular extent.
    a=np.rad2deg(np.arcsin(x/(R+dr)))
    h=s.numpy()*np.sinc(2*dr*60000/c)*np.exp(-4j*np.pi*450000/c*dr)
    bins=np.rint(a*100).astype(int)+65
    return (np.bincount(bins,h.real,minlength=131)+1j*np.bincount(bins,h.imag,minlength=131))[:131]
def make_fields():
    with ProcessPoolExecutor(3) as pool:
        bank=np.stack(list(pool.map(scatter,range(4*K),chunksize=25)))
    np.save(out/'fish.npy',bank)
def fit(n,signal,noise,combine=False):
    A=dictionary(R,'along',[n]*6,angles)
    if combine:
        def project(y):
            return y.reshape(len(y),9,6,n).sum(2).reshape(len(y),-1)/np.sqrt(6)
        A=project(A);signal=project(signal);noise=project(noise)
    A/=np.linalg.norm(A,axis=1,keepdims=True)
    gram=A.conj()@A.T
    i,j=np.triu_indices(len(A),4)
    keep=np.abs(gram[i,j])<.995
    if not keep.any():return None
    i,j=i[keep],j[keep];corr=gram[i,j]
    b=A.conj()@(signal+noise).T
    p=abs(b)**2
    pair=p[i]+abs(b[j]-corr.conj()[:,None]*b[i])**2/(1-abs(corr[:,None])**2)
    delta=pair.max(0)-p.max(0)
    sel=pair.argmax(0)
    detected=delta>np.quantile(delta[:K],.97)
    return detected,np.stack((angles[i[sel]],angles[j[sel]]),axis=1)
def run_fish():
    bank=np.load(out/'fish.npy')
    scale=np.median(abs(bank.sum(1)))
    rng=np.random.default_rng(330)
    mid=np.r_[rng.uniform(-.8,.8,2*K),rng.uniform(-.16,.16,K)]
    gap=np.degrees(2*np.arcsin(.3556/(2*R)))
    targets=mid[2*K:,None]+np.array([-gap/2,gap/2])
    x=np.zeros((3*K,len(fine)),complex)
    for j,a in enumerate(np.r_[mid[:2*K],targets[:,0],targets[:,1]]):
        idx=round(a*100)+200-65
        x[j if j<3*K else j-K,idx:idx+131]+=bank[j]/scale*np.exp(2j*np.pi*rng.random())
    with open(out/'fish.csv','w') as f:
        w=csv.writer(f); w.writerow('sections combined median_ref_snr_db pair_pct false_pct'.split())
        for n in [1,2,3,4]:
            y=x@dictionary(R,'along',[n]*6,fine)
            g=10**(rng.normal(0,.25,(len(y),6*n))/20)*np.exp(1j*np.deg2rad(rng.normal(0,2,(len(y),6*n))))
            y*=np.tile(g,(1,9))
            err=(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))/np.sqrt(2)
            for combo in [False,True]:
                for snr in [25,35]:
                    det,hat=fit(n,y,err*10**(-snr/20),combo)
                    ok=np.max(abs(hat[2*K:]-targets),axis=1)<gap*.25
                    w.writerow([n,combo,snr,100*np.mean(ok&det[2*K:]),100*det[K:2*K].mean()])
if __name__=='__main__':
    make_fields()
    run_fish()
