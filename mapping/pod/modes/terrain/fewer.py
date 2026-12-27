"""Reduce vertical row count without changing the two side transmitters."""
from pathlib import Path
import sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from survey import L,torch,D
sys.path.insert(0,str(here.parents[1]/'lake'))
from residuals import save
reference=L.STAVE.clone()
layouts={3:[0,4.6,15],4:[0,10,18.25,24.5],5:[0,6.75,21.5,31,40.5]}
def trial(k):
    n,seed=k
    pos=torch.tensor(layouts[n],dtype=D)*.001
    L.STAVE=reference.mean()+pos.mean()-pos.flip(0)
    L.M=n
    return save(('nominal',seed))
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        for n in [4,3,5]:
            a=np.stack(list(pool.map(trial,[(n,i) for i in range(200,206)])))
            np.savez_compressed(here/f'rows{n}.npz',errors=a)
            print(n,'done',flush=True)
