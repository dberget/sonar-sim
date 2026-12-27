from stats import *
import csv
with open(root/'summary.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['case','spacing_m','mean_survey_minutes','mean_roll_deg','mean_abs_roll_error_deg','mean_fill_pct','mean_median_error_cm','mean_p90_error_cm','mean_raw_within20_pct','mean_cal_within20_pct','min_cal_within20_pct','mean_deep_within20_pct','min_deep_within20_pct'])
    for case in ['normal','side','weak']:
        a=read(case)
        assert len(a)==296
        for s in np.unique(a['spacing']):
            b=a[a['spacing']==s]
            assert sorted(b['run'])==list(range(8))
            values=[b['metres'].mean()/90,b['angle'].mean(),abs(b['angle']-1).mean(),*[b[k].mean() for k in ('filled','median','p90','raw_good','good')],b['good'].min(),b['deep_good'].mean(),b['deep_good'].min()]
            w.writerow([case,s,*np.round(values,3)])
        for key in ['good','deep_good']:
            print(case,key,'max all, mean',*[max((s for s in np.unique(a['spacing']) if fn(a[key][a['spacing']==s])>=90),default=None) for fn in [np.min,np.mean]])
a=np.load(root/'map17.npz')
np.savetxt(root/'depths17.csv.gz',np.column_stack([v[water] for v in [x,y,Z,a['raw'],a['depth'],a['tracks']]]),fmt=['%.2f','%.2f','%.3f','%.3f','%.3f','%d'],delimiter=',',comments='',header='east_m,north_m,truth_m,uncalibrated_m,calibrated_m,boat_line')
