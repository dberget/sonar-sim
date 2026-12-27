import numpy as np
from pathlib import Path
result=np.genfromtxt(Path(__file__).with_name('cal.csv'),names=True,delimiter=',',dtype=None,encoding='utf8')
if __name__=='__main__':
    for case in ('nominal','weak'):
        for k in dict.fromkeys(result['mode']):
            s=result[(result['mode']==k)&(result['signal']==case)]
            if len(s):
                print(case,k,len(s),*[round(s[j].mean(),2) for j in s.dtype.names[3:]],round(s['recall'].min(),2))
