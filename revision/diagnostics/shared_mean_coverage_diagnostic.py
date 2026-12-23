"""Assess the potential variance gap in shared-signal mean inference."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import numpy as np
from scipy.stats import norm,binomtest
from gated_simulation import draw,fit_gate

Z=norm.ppf(.975)
ROOT=Path(__file__).resolve().parent
JOBS=[(n,j) for n in (400,800) for j in range(12)]

def batch(job):
    n,j=job
    N=20*n
    nfit,Nfit=n//5,N//5
    m,M=n-nfit,N-Nfit
    rho=m/M
    rng=np.random.default_rng(np.random.SeedSequence([20261218,n,j]))
    rows=[]
    for _ in range(1000):
        x,y,f=draw(rng,n,"shared",2)
        xu,_,fu=draw(rng,N,"shared",2)
        xl,xul=x[:nfit],xu[:Nfit]
        pilot=y[:nfit].mean()
        opts,_=fit_gate(xl,xul,f[:nfit],fu[:Nfit],y[:nfit]-pilot,
                        np.ones(nfit),np.ones(Nfit),np.full(nfit,-pilot),np.full(Nfit,-pilot),rho)
        xf,yf,ff=x[nfit:],y[nfit:],f[nfit:]
        xuf,fuf=xu[Nfit:],fu[Nfit:]
        fn,lam=opts[-1]
        rl=yf-lam*fn(xf,ff)
        hu=lam*fn(xuf,fuf)
        est=rl.mean()+hu.mean()
        observed=rl.var(ddof=1)/m+hu.var(ddof=1)/M
        def part(x):
            t=x[:,1]
            coeff=fn(x,np.column_stack((np.ones(len(x)),-np.ones(len(x)))))
            return .5*t, coeff*np.tanh(4*t)
        gl,bl=part(xf)
        gu,bu=part(xuf)
        # Conditional on fitted gate and T, the conditional mean of the estimator
        # is nonzero from the known common linear term. Include it separately
        # to assess the diagnostic normal interval about that conditional mean.
        vl=(1-lam)**2*.81+(1-lam*bl)**2+.12
        vu=lam**2*(.81+bu**2)
        exact_cond=(vl.sum()/m**2+vu.sum()/M**2)
        exact_integrated=exact_cond+(1-lam)**2/12/m+lam**2/12/M
        rows.append((est, observed, exact_integrated,
                     (1-lam)*gl.mean()+lam*gu.mean(),exact_cond))
    return n,np.array(rows)

if __name__=="__main__":
    out={400:[],800:[]}
    with ProcessPoolExecutor(max_workers=6) as e:
        for i,(n,a) in enumerate(e.map(batch,JOBS)):
            out[n].append(a)
            print(n,i,flush=True)
    with (ROOT/"shared_mean_followup.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["n","N","reps","variance","coverage","wilson_low","wilson_high","rms_se_over_sd","rms_se_over_conditional_component_benchmark","bias"])
        for n,x in out.items():
            a=np.concatenate(x); sd=a[:,0].std(ddof=1)
            for label,err,var in (("sandwich",a[:,0], a[:,1]),
                                  ("oracle_se_marginalized_common_term", a[:,0], a[:,2]),
                                  ("oracle_conditional_centered", a[:,0]-a[:,3], a[:,4])):
                count=(abs(err)<=Z*np.sqrt(var)).sum()
                ci=binomtest(count,len(var)).proportion_ci(.95,"wilson")
                w.writerow([n,20*n,len(a),label,count/len(a),ci.low,ci.high,
                            np.sqrt(var.mean())/(sd if label!="oracle_conditional_centered" else err.std(ddof=1)),
                            np.sqrt(var.mean()/a[:,2].mean()),err.mean()])
