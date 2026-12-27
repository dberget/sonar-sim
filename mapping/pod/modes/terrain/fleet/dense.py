from bench import *
def dense(seed):
    plans=[(m,d) for m in ('long','short','long+','short+','rings') for d in (6,8,10)]+[('cross',d) for d in (12,15,18)]
    return next(trial(seed,subset=plans))
if __name__=='__main__':
    start=time.time()
    with ProcessPoolExecutor(6) as pool,open(out/'dense.csv','w') as f:
        w=csv.writer(f)
        w.writerow((out/'runs.csv').read_text().splitlines()[0].split(','))
        for j,r in enumerate(pool.map(dense,range(128))):
            w.writerows(r);f.flush()
            if j%12==0:print(j,round(time.time()-start,1),flush=True)
