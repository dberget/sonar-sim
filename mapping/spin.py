"""Horizontal scan test at a single common slant-range gate."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

C=1480.
F=np.array([390.,450.,510.])*1000
T=(np.arange(16)-7.5)*.06
BEAR=np.arange(-12.,12.01,.25)
SPEED=np.arange(-30,31,1)*.001
MODES=['fixed','sweep4','sweep10','sweep20','rpm5','rpm10','rpm20']
NCAL=320
NTEST=480

def heading(mode,t):
    if mode=='fixed': return np.zeros_like(t)
    if mode.startswith('rpm'):return float(mode[3:])*6*t
    return float(mode[5:])*np.sin(2*np.pi*t)

def steering(mode,d,n,arm,bear,yaw=None,lag=True):
    # TX at the center of a horizontal row. Point targets at pivot distance d.
    # Rotation during travel changes every receive position.
    theta=np.deg2rad(np.asarray(bear)[:,None,None])
    t=T[None,:,None]
    err=0 if yaw is None else yaw[:,:,None]
    tx=theta-np.deg2rad(heading(mode,t)+err)
    lt=np.hypot(d*np.cos(tx)-arm,d*np.sin(tx))
    off=(np.arange(n)-(n-1)/2)*.0085
    time=t+2*lt/C if lag else t
    rx=theta-np.deg2rad(heading(mode,time)+err)
    lr=np.hypot(d*np.cos(rx)-arm,d*np.sin(rx)-off)
    base=d-arm
    # Work at the center frequency in each band (stop-and-hop).
    path=(lt-base)+(lr-base)
    a=np.where(np.cos(tx)>0,d*np.sin(tx)/lt,0)
    b=(d*np.sin(rx)-off)/lr
    out=[]
    for f in F:
        gain=np.sinc(.008*f/C*a)*np.sinc(.008*f/C*b)*((np.cos(tx)>0)&(np.cos(rx)>0))
        out.append(gain*np.exp((-2j*np.pi*f/C)*path))
    return np.array(out,dtype='complex64')

def doppler(v):
    return np.exp(-4j*np.pi/C*F[:,None,None]*np.asarray(v)[None,:,None]*T).astype('complex64')

def draws(d,n,boost,seed=31072):
    # Same underlying scenes for every program and both row lengths.
    m=NCAL+NTEST
    rng=np.random.default_rng(seed)
    bear=rng.uniform(-10,10,m)
    rock=rng.uniform(-10,10,m)
    vr=rng.uniform(-.03,.03,m)
    ts=rng.uniform(-5,5,m)
    rnd=lambda shape:np.exp(2j*np.pi*rng.random(shape))
    # Equal on-axis total post-integration SNR of 19 dB for 12 RX at 15m
    # before range scaling. Rock 12-24 dB above nominal fish.
    loss=10**(-.22e-6*(F/1000)**2*2*(d-15)/20)*(15/d)**2
    strength=10**((19+boost)/20)/np.sqrt(16*12*3)*loss[:,None]
    fish=strength*10**(ts/20)*rnd((3,m))
    clutter=strength*10**(rng.uniform(12,24,m)/20)*rnd((3,m))
    yaw=rng.normal(0,.04,(m,16))
    ch=10**(rng.normal(0,.4,(3,m,38))/20)*np.exp(1j*np.deg2rad(rng.normal(0,3,(3,m,38))))
    noise=(rng.normal(size=(3,m,16,38))+1j*rng.normal(size=(3,m,16,38)))/np.sqrt(2)
    return bear,rock,vr,fish,clutter,yaw,ch[:,:,:n],noise[:,:,:,:n]

def score(raw,bank,method):
    # Locate and subtract the strongest stationary reflector. Costly matrix
    # products are shared across all candidate velocities.
    f,m,t,n=raw.shape
    b=bank.shape[1]
    z=bank.reshape(f,b,-1)
    energy=(abs(z)**2).sum(2)
    matched=raw.reshape(f,m,-1)@z.conj().transpose(0,2,1)
    idx=(abs(matched)**2/energy[:,None]).sum(0).argmax(1)
    amp=np.take_along_axis(matched,idx[None,:,None],axis=2)[:,:,0]/energy[:,idx]
    res=raw-bank[:,idx]*amp[:,:,None,None]
    if method!='burst':
        # Refine static bearing by fitting the peak of the local power curve.
        p=(abs(matched)**2/energy[:,None]).sum(0)
        ii=idx.clip(1,b-2)
        left,mid,right=[p[np.arange(m),ii+k] for k in [-1,0,1]]
        shift=np.clip(.5*(right-left)/np.maximum(2*mid-left-right,1e-12),-.5,.5)
        rock=bank[:,idx]+(.5*shift[None,:,None,None]*(bank[:,ii+1]-bank[:,ii-1])).astype('complex64')
        def project(x,u):
            return x-u*((x*u.conj()).sum(-1)/np.maximum((abs(u)**2).sum(-1),1e-7))[...,None]
        res=project(raw,rock)
        if method=='wide':
            slope=project(bank[:,ii+1]-bank[:,ii-1],rock)
            res=project(res,slope)
    # Beamform per ping, then match the same physical speed in all three bands.
    beam=res.transpose(0,2,1,3)@bank.conj().transpose(0,2,3,1)
    power=np.zeros((m,b,len(SPEED)),np.float32)
    ph=doppler(SPEED).conj().transpose(0,2,1)
    for j in range(f):
        power+=abs(beam[j].transpose(1,2,0).copy()@ph[j])**2/energy[j,:,None]
    best=power.max(2)
    return best.max(1),BEAR[best.argmax(1)]

def run(args,seed=31072,facets=False):
    d,n,mode,arm,lag,method,boost=args
    bear,rock,vr,fish,clutter,yaw,ch,noise=draws(d,n,boost,seed)
    bank=steering(mode,d,n,arm,BEAR,lag=lag)
    v=steering(mode,d,n,arm,bear,yaw)
    fixed=steering(mode,d,n,arm,rock,yaw)
    if facets:
        # Independent diffuse returns at the same range, spread over 40 cm.
        rng=np.random.default_rng(seed+1)
        for _ in range(4):
            side=rock+np.rad2deg(rng.uniform(-.2,.2,len(rock))/d)
            weight=.25*np.exp(2j*np.pi*rng.random((3,len(rock))))
            fixed+=steering(mode,d,n,arm,side,yaw)*weight[:,:,None,None]
        fixed/=np.sqrt(1.25)
    blank=(fixed*clutter[:,:,None,None]*ch[:,:,None]+noise).astype('complex64')
    add=(v*fish[:,:,None,None]*doppler(vr)[:,:,:,None]*ch[:,:,None]).astype('complex64')
    negative,_=score(blank,bank,method)
    positive,angle=score((blank+add)[:,NCAL:],bank,method)
    threshold=np.quantile(negative[:NCAL],.97,method='higher')
    good=abs(angle-bear[NCAL:])<=1.5
    hit=good&(positive>threshold)
    fp=negative[NCAL:]>threshold
    def pct(x):return round(100*x.mean(),2)
    def db(u):return round(10*np.log10((abs(steering(mode,d,n,arm,[u]))**2).sum()/(3*16*n)),2)
    return [d,n,mode,round(arm*1000),int(lag),db(0),db(10),round(threshold,3),hit.sum(),fp.sum(),pct(hit),pct(fp),pct(hit[abs(bear[NCAL:])<4]),pct(hit[abs(bear[NCAL:])>=7]),pct(hit[abs(vr[NCAL:])<.005]),pct(good),method,boost]

def main():
    jobs=[(d,n,mode,arm,True) for d in [15,40] for n in [12,38] for mode in MODES for arm in ([0] if mode=='fixed' else [0,.16])]
    jobs.extend((d,n,mode,.16,False) for d in [15,40] for n in [12,38] for mode in ['sweep4','sweep10','rpm10'])
    jobs=[(*job,m,boost) for job in jobs for m in ['burst','ping','wide'] for boost in ([0,20] if job[0]==40 else [0]) if job[3]==0 or m=='ping']
    path=Path(__file__).parent/'results'/'spin.csv'
    with ProcessPoolExecutor(max_workers=3) as pool,path.open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['distance_m', 'rx', 'mode', 'pivot_mm', 'compensate', 'center_db', 'edge_db', 'threshold', 'hits', 'false', 'hit_pct', 'false_pct', 'center_pct', 'edge_pct', 'slow_pct', 'localized_pct', 'method', 'boost_db'])
        for i,row in enumerate(pool.map(run,jobs)):
            writer.writerow(row)
            f.flush()
            if i%8==0: print(i,row,flush=True)

if __name__=='__main__':main()
