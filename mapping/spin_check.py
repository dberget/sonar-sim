"""Independent fixed, oscillating and spinning comparisons with same-range clutter."""
from spin import Path, ProcessPoolExecutor, csv, run


def repeat(args):
    return [*run(args[:-1],seed=82952,facets=args[-1]),int(args[-1])]

if __name__=='__main__':
    rows=[(d,n,mode,arm,True,method,boost,facets)
          for d,boost in [(15,0),(40,0),(40,20)]
          for n,method in [(12,'ping'),(38,'wide')]
          for mode,arm in [('fixed',0),('sweep4',.16),('sweep10',0),('rpm5',0),('rpm10',0),('rpm20',0)]
          for facets in [False,True]]
    results=Path(__file__).parent/'results'
    with ProcessPoolExecutor(max_workers=3) as pool,(results/'spin_check.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow([*next(csv.reader((results/'spin.csv').open())),'cluster'])
        for row in pool.map(repeat,rows):w.writerow(row);f.flush()
