from named import *
for i in range(8):
 if i<6: d=np.genfromtxt('mean%dR.csv'%i,delimiter=',');truth=0
 else:
    files=[Path('ee%d.csv'%j) for j in range(i-6,40,2)]
    if not any(f.exists() for f in files):continue
    d=np.vstack([np.genfromtxt(f,delimiter=',') for f in files if f.exists()]);truth=binary_truth();print(i,len(d),'solver failures',np.sum((d[:,2:]!=0).any(1)))
 ok=np.isfinite(d).all(1)&(d[:,2:]==0).all(1)
 a,w=d[ok,:2].T
 print(i,len(a),np.mean(abs(a-truth)<=w/2),w.mean(),w.max(),max(abs(a-truth)))
