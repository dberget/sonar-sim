"""Paired virtual passes. Run with mapping's torch environment."""
from pathlib import Path
import sys,os,math,json,time
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent
os.chdir(root.parent)
sys.path.insert(0,str(root.parent))
import torch
import mud as m, lake3d as L
from consumer import CG,est
torch.set_num_threads(1)
D=torch.float64
# Distance down the sloping face from the transmitter to each Rx.
L.STAVE=torch.tensor([48-x for x in reversed(CG['6x40.5'])],dtype=D)/1000
L.M=len(L.STAVE)
assert abs(L.SZ/3-.150)<1e-8
def run(args):
    scenario,seed=args
    snr=10 if scenario=='weak' else 20
    m.CFG.update(m.B,snr=snr)
    lake=L.Lake(seed,4.,'hump')
    g=L.G(seed+77)
    fixed=torch.randn(1,generator=g,dtype=D).item()
    returns=[]
    for i in range(134):
        t=.15*i
        bx=1.5*t
        roll=math.radians(3)*math.sin(2.1*t+seed)
        yaw=math.radians(1.5)*math.sin(1.3*t)
        # Coordinate convention of mud.ping is positive depth.
        bz=.260-.054*math.cos(m.TA)+.12*math.sin(1.7*t+1)
        z=m.ping(lake,bx,.044,bz,roll,yaw,.05,g)
        z+=z[:,600:].abs().square().mean().sqrt()*.03*torch.randn(L.M,L.NR,dtype=m.Cx,generator=g)
        jitter=torch.randn(1,generator=g,dtype=D).item()
        th,ok=est(z,('beam','delay',0))
        returns.append((bx,bz,roll,yaw,th,ok,jitter))
    # Reprocess identical echoes under different roll calibration assumptions.
    return [reconstruct(name,seed,lake,returns,fixed,sigma,delta)
            for name,sigma,delta in ([('weak',.3,0)] if scenario=='weak' else
            [('nominal',.3,0),('shim',.3,1),('aligned',.1,0)])]
def reconstruct(scenario,seed,lake,returns,fixed,roll_error,offset):
    bias=roll_error*fixed+offset
    points=[]
    for bx,bz,roll,yaw,angle,valid,jitter in returns:
        measured=roll+math.radians(bias+.3*roll_error*jitter)
        th=angle-measured
        ok=valid.clone()
        r=L.TI/L.FS*L.c/2
        mid=L.STAVE.mean().item()/2
        y=r*torch.cos(th)
        dz=r*torch.sin(th)+bz+mid*math.cos(measured-m.TA)
        ok &= (th>0)&(dz>1)&(dz<12)
        points.append(torch.stack([bx+y[ok]*math.sin(yaw),.044+y[ok]*math.cos(yaw)+mid*math.sin(measured-m.TA),dz[ok]],1))
    p=torch.cat(points)
    T=lake.bottom(L.gx,L.gy)
    E=torch.full_like(T,float('nan'))
    ix,iy=(p[:,0]/.5).floor().long(),((p[:,1]-1)/.5).floor().long()
    ok=(ix>=0)&(ix<T.shape[0])&(iy>=0)&(iy<T.shape[1])
    key=ix[ok]*T.shape[1]+iy[ok]
    keys,order=key.sort()
    values=p[ok,2][order]
    u,cnt=keys.unique_consecutive(return_counts=True)
    for a,v in zip(u.tolist(),values.split(cnt.tolist())):
        if len(v)>=3: E.view(-1)[a]=v.median()
    print(scenario,seed,'bias',round(bias,3),'coverage',round(E.isfinite().double().mean().item(),3),flush=True)
    return (scenario,seed,bias,(E-T).numpy(),T.numpy())
if __name__=='__main__':
    import numpy as np
    start=time.time()
    cases=['nominal','weak']
    seeds=range(200,200+int(sys.argv[1]))
    data={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        batches=pool.map(run,[(n,s) for n in cases for s in seeds])
        for name,seed,bias,e,t in (row for batch in batches for row in batch):
            data.setdefault(name,[]).append(e)
            if name=='nominal' and seed==200: np.savez(root/'example.npz',truth=t,error=e)
            if len(data[name])!=len(seeds):continue
            errors=np.abs(np.stack(data[name]))*100
            bands={}
            for lo,hi in [(1,25),(1,5),(5,10),(10,15),(15,20),(20,25)]:
                a=errors[:,:,2*(lo-1):2*(hi-1)]
                bands[f'{lo}-{hi}']=dict(coverage_pct=100*np.isfinite(a).mean(),median_cm=np.nanmedian(a),p90_cm=np.nanpercentile(a,90),within_20cm_pct=100*(a<=20).mean(),over_50cm_of_filled_pct=100*(a>50).sum()/np.isfinite(a).sum())
            (root/(name+'.json')).write_text(json.dumps({'seeds':list(seeds),'bands':bands},indent=2))
            print(name,bands['1-25'],time.time()-start,flush=True)
