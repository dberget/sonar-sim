from routes import *
a=np.genfromtxt(here/'check.csv',names=True,delimiter=',',dtype='U12,i4,i4,U8'+',f8'*13,encoding='utf8')
def summary():
    for case in ['nominal','weak']:
        for full in [False,True]:
            g=a[(a['case']==case)&(full|(a['rep']==0))]
            ref=g[g['route']=='15']
            for route in ['15','24','one','line','arc','three']:
                r=g[g['route']==route]
                print(case,len(r),route,*(round(np.mean(r[k]),3) for k in ['distance','filled','good','p90','p95','half_foot','half_all','overdeep_ft']),sum(r['good']>=ref['good']))
if __name__=='__main__':summary()
