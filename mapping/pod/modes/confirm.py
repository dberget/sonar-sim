from search import *
if __name__=='__main__':
    d=variants()
    jobs=[(key,d[key],r,s,1800,25000) for r,s,keys in [
        (20,25,['A','B','C','D','mix23-5','mix17-4','tri23-6','tri17-6','qmix1','qmix2','qmix3','qmix4','qmix5']),
        (30.48,25,['B','C','D']),(30.48,35,['B','C','D','tri23-6']),(20,35,['A','B','H1','H2','H3','H4','H5','C'])] for key in keys]
    with ProcessPoolExecutor(2) as pool,open(out/'confirm.csv','w') as f:
        w=csv.writer(f);w.writerow('layout ports_per_side m dB equal_pct weaker_pct false_pct'.split())
        for a in pool.map(job,jobs):
            name=a[0][1]
            w.writerow([name,count(d[name]),*a[0][2:4],a[0][6],a[1][6],a[0][7]]);f.flush()
