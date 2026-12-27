"""Independent acoustic runs to estimate system bias as a function of range."""
from pathlib import Path
import sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from residuals import save
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        a=np.stack(list(pool.map(save,[('nominal',i) for i in range(300,304)])))
    np.savez_compressed(folder/'calibration.npz',errors=a)
