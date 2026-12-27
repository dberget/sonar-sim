from validate import *
def samples(z):
    g=contourpy.contour_generator(x=x[0],y=y[:,0],z=smooth(z),corner_mask=False)
    lines={}
    for ft in range(1,24):
        pts=[]
        for p in g.lines(ft*.3048):
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            d=np.arange(.125,s[-1],.25)
            if d.size:pts.append(np.column_stack([np.interp(d,s,c) for c in p.T]))
        if pts:lines[ft]=np.vstack(pts)
    return lines
def calc(src,dst):
    return np.concatenate([cKDTree(dst[k]).query(p)[0] if k in dst else np.full(len(p),np.inf) for k,p in src.items()])
truth=samples(Z)
if __name__=='__main__':
    with open(here/'offsets.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['case','route','direction','median_m','p90_m','p95_m','within_1m_pct','unmatched_pct'])
        for case in ('nominal','weak'):
            data=np.load(here/(case+'_paths.npz'))
            for route in ['baseline','initial','single','two','triple']:
                est=samples(data[route])
                for direction,d in [('drawn_to_true',calc(est,truth)),('true_to_drawn',calc(truth,est))]:
                    w.writerow([case,route,direction,*np.round(np.percentile(d,[50,90,95],method='nearest'),3),round(100*(d<=1).mean(),2),round(100*np.isinf(d).mean(),2)])
