from analyze import *
from collections import Counter
full=np.r_[a,np.genfromtxt(out/'dense.csv',delimiter=',',dtype=None,names=True,encoding='utf8')]
totals=stats(full)
def table():
    assert len(full)==6400 and len(set(zip(full['seed'],full['pattern'],full['spacing'])))==6400
    assert np.isfinite(full['minutes']).all()
    h='pattern spacing lakes median_minutes mean_recall mean_precision measured_within_20cm median_p95cm pass_recall_pct pass_both_pct transit_pct'.split()
    with open(out/'summary.csv','w') as f:
        w=csv.writer(f);w.writerow(h);w.writerows(totals)
    with open(out/'families.csv','w') as f:
        w=csv.writer(f);w.writerow(['family',*h])
        for family_name in family:
            for row in stats(full[full['family']==family_name]):w.writerow([family_name,*row])
    with open(out/'winners.csv','w') as f:
        w=csv.writer(f);w.writerow(full.dtype.names);w.writerows(best(full))
    print('threshold both',len(best(full)),Counter(best(full)['pattern']))
    for name in family:
        b=full[full['family']==name]
        wins=best(b)
        print(name,len(wins),Counter(wins['pattern']), 'best fixed',max(stats(b),key=lambda v:(v[9],-v[3]))[:10])
    print('Top 8 by success')
    for x in sorted(totals,key=lambda v:(-v[9],v[3]))[:8]:print(x)
if __name__=='__main__':table()
