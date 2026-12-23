from named import binary_truth
import numpy as np, csv
with open('named.csv') as f:
 rows=[x for x in csv.DictReader(f) if x['method']=='SADA' and x['task']!='linear slope']
with open('comparison.csv','w') as f:
 w=csv.writer(f);w.writerow('task scenario n N previous_width previous_cov previous_fail valid solver_failed invalid_width covered official_width official_median official_max coverage_given_valid valid_and_covered'.split())
 for i,row in enumerate(rows):
  if i<6:d=np.genfromtxt('mean%dR.csv'%i,delimiter=',');truth=0
  else:d=np.vstack([np.genfromtxt('ee%d.csv'%j,delimiter=',') for j in range(i-6,40,2)]);truth=binary_truth()
  solved=(d[:,2:]==0).all(1)
  ok=np.isfinite(d).all(1)&solved
  a,b=d[ok,:2].T
  c=sum(abs(a-truth)<=b/2)
  assert len(d)==2000
  w.writerow([row[k] for k in 'task scenario n N width coverage failures'.split()]+[len(a),sum(~solved),sum(solved&~ok),c,b.mean(),np.median(b),b.max(),c/len(a),c/len(d)])
