"""Paired mapping trials. Sum all along-track segments before elevation estimation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
import survey as S
import torch
def trial(args):
    n,seed=args
    rng=np.random.default_rng(1111+seed)
    length=.150
    width=(length-(n-1)*.00025)/n
    centers=(torch.arange(n,dtype=S.D)-(n-1)/2)*(width+.00025)
    gain=torch.tensor(10**(rng.normal(0,.25,(6,n))/20)*np.exp(1j*np.deg2rad(rng.normal(0,2,(6,n)))))
    def pattern(az,lam):
        u=torch.sin(az)/lam
        return width/length*torch.sinc(length*u)*torch.sinc(width*u)*(gain@torch.exp(2j*np.pi*centers[:,None]*u))
    old=S.m.ping
    old_reconstruct=S.reconstruct
    def ping(*a,**kw):
        return old(*a,**kw,row_pattern=pattern if n>1 else None)
    def reconstruct(name,seed,lake,returns,fixed,sigma,offset):
        if name=='nominal':
            return old_reconstruct(name,seed,lake,returns,0.,.3,0)
    S.m.ping=ping
    S.reconstruct=reconstruct
    try:
        e=S.run(('nominal',seed))[0][3]
        print(n,seed,'complete',flush=True)
        return e
    finally:
        S.m.ping=old
        S.reconstruct=old_reconstruct
if __name__=='__main__':
    seeds=range(200,206)
    cached=np.load(folder.parent/'lake/nominal.npz')['errors']
    with ProcessPoolExecutor(4) as pool:
        jobs={(n,s):pool.submit(trial,(n,s)) for s in seeds for n in (2,4)}
        control=pool.submit(trial,(1,200))
        for n in [2,4]:
            a=np.stack([jobs[n,s].result() for s in seeds])
            np.savez_compressed(folder/f'bank{n}.npz',errors=a)
        assert np.allclose(control.result(),cached[0],equal_nan=True)
        print('Baseline seed 200 matches archived echoes')
