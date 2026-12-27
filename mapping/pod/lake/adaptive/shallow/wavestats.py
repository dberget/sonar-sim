import numpy as np
from pathlib import Path
raw=np.genfromtxt(Path(__file__).with_name('wave.csv'),delimiter=',',names=True)
if __name__=='__main__':
    for d in np.unique(raw['offset']):
        for k in [2,3,4]:
            a=raw['depth'][(raw['offset']==d)&(raw['feet']==k)]-k*.3048
            print(d,k,len(a),round(np.isfinite(a).mean(),2),np.round(np.nanpercentile(a,[10,50,90]),3))
