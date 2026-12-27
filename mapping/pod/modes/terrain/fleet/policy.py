"""Two-fold evaluation, favor the fastest plan among those with highest training pass count."""
from results import *
picks=[]
with open(out/'choices.csv','w') as f:
    w=csv.writer(f);w.writerow(['family','test_half','pattern','spacing','n_pass','n_test','mean_minutes'])
    for fam in family:
        for j in (0,1):
            b=full[full['family']==fam]
            hold=(b['seed']//8)%2==j
            m,s,*_=max(stats(b[~hold]),key=lambda v:(v[9],-v[3]))
            test=b[hold&(b['pattern']==m)&(b['spacing']==s)]
            picks.extend(test)
            w.writerow([fam,j,m,s,len(best(test)),len(test),test['minutes'].mean()])
picks=np.array(picks)
assert len(np.unique(picks['seed']))==len(picks)==128
def report(label,d):
    print(label,len(best(d)),np.round([np.median(d['minutes']),d['minutes'].sum()/60,d['recall'].mean(),d['precision'].mean(),d['within20'].mean()],2))
report('policy',picks)
for m,s in [('long',15),('long',24),('long+',12),('long+',6),('short',18),('rings',6)]:
    report(m+str(s),full[(full['pattern']==m)&(full['spacing']==s)])
