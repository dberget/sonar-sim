from lake import *
def read(case):
    return np.genfromtxt(root/(case+'.csv'),delimiter=',',names=True,encoding='utf-8',dtype=None)
def stats(case):
    a=read(case)
    for s in np.unique(a['spacing']):
        g=a[a['spacing']==s]
        print(s,*[round(g[k].mean(),1) for k in ['filled','good','deep_filled','deep_good','p90','raw_good','angle']],round(g['deep_good'].min(),1))
if __name__=='__main__':
    import sys
    for case in sys.argv[1:]:stats(case)
