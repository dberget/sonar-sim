from routes import *
def rows(case):
    a=np.genfromtxt(here/'scores.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    a=a[a['case']==case]
    return {k:a[a['budget']==k] for k in dict.fromkeys(a['budget'])}
if __name__=='__main__':
 for case in ['nominal','weak']:
    r=rows(case)
    for k,v in r.items():
        print(case,k,*(round(v[f].mean(),2) for f in ['distance','filled','good','med','p90','deepgood']),sum(v['good']>=r['ref']['good']),','.join(w[4:-2] for w in v['route']))
