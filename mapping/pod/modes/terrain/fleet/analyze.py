from bench import *
a=np.genfromtxt(out/'runs.csv',delimiter=',',dtype=None,names=True,encoding='utf8')
def grouped(a):
    keys=list(dict.fromkeys(zip(a['pattern'],a['spacing'])))
    return [(m,s,a[(a['pattern']==m)&(a['spacing']==s)]) for m,s in keys]
def stats(a):
    return [[m,s,len(v),*np.round([np.median(v['minutes']),np.mean(v['recall']),np.mean(v['precision']),np.mean(v['within20']),np.median(v['p95cm']),np.mean(v['recall']>=95)*100,np.mean((v['recall']>=95)&(v['precision']>=95))*100,np.mean(v['transfer']/(v['active']+v['transfer']))*100],2)] for m,s,v in grouped(a)]
def best(a):
    wins=[]
    for seed in np.unique(a['seed']):
        b=a[a['seed']==seed]
        good=b[(b['recall']>=95)&(b['precision']>=95)]
        if len(good):wins.append(good[good['minutes'].argmin()])
    return np.array(wins,dtype=a.dtype)
if __name__=='__main__':
    from collections import Counter
    for row in stats(a): print(' '.join(map(str,row)))
    print(len(a),len(best(a)),Counter(best(a)['pattern']))
    for f in family:
        b=a[a['family']==f];w=best(b)
        print(f,len(w),Counter(w['pattern']),max(stats(b),key=lambda k:k[4])[:6])
