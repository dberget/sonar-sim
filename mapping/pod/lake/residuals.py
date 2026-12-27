"""Build an empirical strip library using the existing acoustic model."""
from pathlib import Path
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
import survey
def save(s):
    # Remove the fixed IMU term. Keep simulated pulse-to-pulse roll jitter.
    original=survey.reconstruct
    def capture(name,seed,lake,returns,fixed,sigma,offset):
        return original(name,seed,lake,returns,0,.3,0)
    survey.reconstruct=capture
    try:
        case,seed=s
        result=survey.run((case,seed))[0]
        return result[3]
    finally: survey.reconstruct=original
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        for case in ('nominal','weak'):
            a=np.stack(list(pool.map(save,[(case,i) for i in range(200,206)])))
            np.savez_compressed(out/(case+'.npz'),errors=a)
