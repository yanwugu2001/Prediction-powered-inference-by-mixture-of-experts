import numpy as np,csv
with open('OLS.csv','w') as f:
 w=csv.writer(f);w.writerow('design implementation valid failed mean_width median_width max_width coverage'.split())
 for sc in ['smooth','sharp','homogeneous','shared']:
    a=np.loadtxt(sc+'.csv',delimiter=',')
    b=np.genfromtxt(sc+'R.csv',delimiter=',')
    for name,p in [('Previous',a[:,[4,6]]),('Official R',b)]:
        ok=np.isfinite(p).all(1);est,width=p[ok].T
        w.writerow([sc,name,sum(ok),sum(~ok),width.mean(),np.median(width),max(width),np.mean(abs(est-.5)<=width/2)])
