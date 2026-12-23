import csv
import sys
from pathlib import Path
import numpy as np
from original_real import load_population,ci,N,U,NF,UF,RHO,Z
from scipy.optimize import minimize
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor

def fit_gate(y,fl,fu,tl,tu):
    s=y-y.mean()
    dl=fl-fl.mean(0);du=fu-fu.mean(0)
    gram=dl.T@dl/(NF-1)+RHO*du.T@du/(UF-1)
    cross=dl.T@s/(NF-1)
    d=np.array([1.,-1.]); base=np.array([0.,1.])
    den=d@gram@d
    weight=float(np.clip(d@(cross-gram@base)/den,0,1)) if den>0 else .5
    c=base+weight*d
    best=c@gram@c-2*cross@c
    xl=np.column_stack([np.ones(len(tl)),tl]);xu=np.column_stack([np.ones(len(tu)),tu])
    diff_l=fl[:,0]-fl[:,1];diff_u=fu[:,0]-fu[:,1]
    def fun(a):
        wl=expit(xl@a);wu=expit(xu@a)
        hl=fl[:,1]+wl*diff_l;hu=fu[:,1]+wu*diff_u
        hl=hl-hl.mean();hu=hu-hu.mean()
        value=hl@hl/(NF-1)+RHO*hu@hu/(UF-1)-2*s@hl/(NF-1)
        gl=(wl*(1-wl)*diff_l)[:,None]*xl
        gu=(wu*(1-wu)*diff_u)[:,None]*xu
        grad=2*((hl-s)@gl)/(NF-1)+2*RHO*(hu@gu)/(UF-1)
        return value,grad
    w=np.clip(weight,1e-5,1-1e-5); aconst=np.clip(np.log(w/(1-w)),-8,8)
    params=None
    for initial in [[0,0],[0,3],[0,-3],[aconst,0]]:
        result=minimize(fun,initial,jac=True,method='L-BFGS-B',bounds=[(-8,8)]*2,options={'maxiter':90,'ftol':1e-10})
        for a in [initial,result.x]:
            val,_=fun(a)
            if val<best-1e-12:best=val;params=np.array(a)
    def predict(f,t):
        w=weight if params is None else expit(params[0]+params[1]*t)
        return w*f[:,0]+(1-w)*f[:,1]
    return predict

def run_dataset(arg):
    name,root,seed=arg
    y,f,t,scale,meta,_=load_population(name,root,seed)
    truth=meta['population_mean']
    rng=np.random.default_rng(seed+1)
    rows=[]
    for rep in range(4000):
        l,u=rng.integers(len(y),size=N),rng.integers(len(y),size=U)
        lf,lh,uf,uh=l[:NF],l[NF:],u[:UF],u[UF:]
        gate=fit_gate(y[lf],f[lf],f[uf],t[lf],t[uf])
        est,var=ci(y[lh],gate(f[lh],t[lh]),gate(f[uh],t[uh]))
        se=np.sqrt(var)*scale;est*=scale
        rows.append([name,rep+1,est,se,2*Z*se,int(abs(est-truth)<=Z*se)])
    print(name,np.mean([r[-2] for r in rows]),np.mean([r[-1] for r in rows]),flush=True)
    return rows
if __name__=='__main__':
    root=Path(sys.argv[1])
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(run_dataset,[('california_housing',root,202612151),('bike_sharing',root,202612152)]))
    with open('fixed_real.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['dataset','replicate','estimate','standard_error','width','covered']);writer.writerows(sum(rows,[]))
