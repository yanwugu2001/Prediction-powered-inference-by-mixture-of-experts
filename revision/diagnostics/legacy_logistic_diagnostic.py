"""20-dimensional binary DGP diagnostic inspired by the archived classifier notebook."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

nodes, weights = hermgauss(70)
z=nodes*np.sqrt(2)
w=weights/np.sqrt(np.pi)
beta=np.r_[np.full(10, 5/np.sqrt(10)),np.zeros(10)]
p=expit(5*z[:,None]+z[None,:])@w
scale=brentq(lambda k: (z*w)@(expit(k*z)-p), 1, 8)/5
truth=scale*beta
Z=norm.ppf(.975)
ROOT=Path(__file__).resolve().parent

def batch(job):
    n, j=job
    rng=np.random.default_rng(np.random.SeedSequence([20261217,n,j]))
    rows=[]
    for _ in range(500):
        x=rng.standard_normal((n,20))
        y=rng.binomial(1,expit(x@beta+rng.standard_normal(n)))
        est=np.zeros(20)
        for _ in range(60):
            p=expit(x@est)
            H=(x.T*(p*(1-p)))@x/n
            step=np.linalg.solve(H,x.T@(y-p)/n)
            est+=step
            if np.max(abs(step))<1e-9:
                break
        assert np.max(abs(step))<1e-9
        p=expit(x@est)
        H=(x.T*(p*(1-p)))@x/n
        B=np.cov((y-p)[:,None]*x, rowvar=False, bias=True)/n
        a=np.linalg.inv(H)[0]
        rows.append((est[0], B[0,0], a@B@a))
    return n,np.array(rows)

if __name__=="__main__":
    out={500:[],1000:[]}
    with ProcessPoolExecutor(max_workers=6) as e:
        for n,a in e.map(batch,[(n,j) for n in out for j in range(8)]):
            out[n].append(a)
    with (ROOT/"legacy_logistic_check.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["n","reps","interval","target","coverage","rms_se","bias"])
        for n,arrays in out.items():
            est,v0,v1=np.concatenate(arrays).T
            for label,target,v in [("Score covariance",truth[0],v0),
                                   ("Sandwich",truth[0],v1),
                                   ("Sandwich, latent coefficient",beta[0],v1)]:
                w.writerow([n,len(est),label,target,np.mean(abs(est-target)<=Z*np.sqrt(v)),
                            np.sqrt(v.mean()),(est-target).mean()])
