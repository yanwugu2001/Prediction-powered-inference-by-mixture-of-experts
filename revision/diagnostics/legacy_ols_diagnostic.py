"""Controlled check of residual-based variance in the legacy linear OLS design."""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import norm, t

OUT = Path(__file__).with_name("legacy_ols_check.csv")
rng = np.random.default_rng(90425)
rows = []
for n in (200,500):
    reps,p,sigma=10000,20,10.
    X=rng.standard_normal((reps,n,p))
    y=sigma*rng.standard_normal((reps,n))
    # Coefficient error is equivalent to fitting the innovation alone.
    G=np.linalg.inv(np.einsum("bnp,bnq->bpq",X,X))
    est=np.einsum("bpq,bq->bp",G,np.einsum("bnp,bn->bp",X,y))
    residual=y-np.einsum("bnp,bp->bn",X,est)
    w=np.einsum("bnp,bp->bn",X,G[:,:,0])
    leverage=np.einsum("bnp,bpq,bnq->bn",X,G,X)
    var={
        "HC0": np.sum(w**2*residual**2,axis=1),
        "HC1": np.sum(w**2*residual**2,axis=1)*n/(n-p),
        "HC2": np.sum(w**2*residual**2/(1-leverage),axis=1),
        "classical_t": np.sum(residual**2,axis=1)/(n-p)*G[:,0,0],
        "known_conditional_se": sigma**2*G[:,0,0],
    }
    for method,v in var.items():
        critical=t.ppf(.975,n-p) if method=="classical_t" else norm.ppf(.975)
        coverage=np.mean(np.abs(est[:,0])<=critical*np.sqrt(v))
        rows.append([n,p,reps,method,coverage,np.sqrt(np.mean(v)/np.mean(var["known_conditional_se"]))])
    del X,y,G,est,residual,w,leverage
with OUT.open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["n","p","reps","method","coverage","rmse_over_oracle"])
    w.writerows(rows)
