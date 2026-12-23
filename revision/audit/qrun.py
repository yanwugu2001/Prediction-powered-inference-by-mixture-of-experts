from unsmoothed_quantile_simulation import *
import ctypes as ct
lib=ct.CDLL(str(Path(__file__).resolve().with_name('sweep.so')))
lib.sweep.argtypes=[ct.c_int]*3+[np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')]*4
lib.sweep.restype=None
def run(args):
    seed,reps,design,n,N=args
    rng=np.random.default_rng(seed)
    q=.5;truth=0.;rho=n/N
    data=[]
    b_grid=np.linspace(-.25,.25,21)
    w_grid=np.linspace(0.,1.,21)
    for rep in range(reps):
        if design == "appendix_example":
            xl = rng.uniform(-1.0, 1.0, n)
            yl = xl + rng.uniform(-0.5, 0.5, n)
            xu = rng.uniform(-1.0, 1.0, N)
            preds_l = xl[None, :] - b_grid[:, None]  # (21, n)
            preds_u = xu[None, :] - b_grid[:, None]  # (21, N)
            # Single expert: b = 0.2 (shifted expert)
            s_l = (xl - 0.2)[None, :]
            s_u = (xu - 0.2)[None, :]
        elif design == "two_expert_mix":
            xl = rng.uniform(-1.0, 1.0, (n, 2))
            yl = xl[:, 0] + xl[:, 1] + rng.uniform(-0.5, 0.5, n)
            xu = rng.uniform(-1.0, 1.0, (N, 2))
            f1_l = xl[:, 0] + 0.2 * xl[:, 1] + 0.15
            f2_l = 0.2 * xl[:, 0] + xl[:, 1] - 0.15
            f1_u = xu[:, 0] + 0.2 * xu[:, 1] + 0.15
            f2_u = 0.2 * xu[:, 0] + xu[:, 1] - 0.15
            preds_l = w_grid[:, None] * f1_l[None, :] + (1.0 - w_grid[:, None]) * f2_l[None, :]
            preds_u = w_grid[:, None] * f1_u[None, :] + (1.0 - w_grid[:, None]) * f2_u[None, :]
            s_l = f1_l[None, :]
            s_u = f1_u[None, :]
        else:
            raise ValueError(design)
        base=conv_quantile_ci(yl,q,truth)
        result=np.zeros(6)
        lib.sweep(n,N,len(preds_l),yl,preds_l,preds_u,result)
        # Fixed central mixture b=0 or w=.5
        def fixed(l,u):
            a=(yl<=0).astype(float)-(l<=0)
            h=(u<=0).astype(float)
            sc=a.mean()+h.mean()-.5
            return abs(sc)<=Z975*np.sqrt(a.var(ddof=1)/n+h.var(ddof=1)/N)
        data.append([*base,*result,fixed(preds_l[10],preds_u[10]),fixed(s_l[0],s_u[0])])
    return np.array(data)
if __name__=='__main__':
    with ProcessPoolExecutor(7) as p,open('quantiles.csv','w') as out:
        w=csv.writer(out);w.writerow('model ratio labcov lablen cov length labfreq bias variance components fixedcov singlecov scoreSD seSD disconnected'.split())
        for i in range(6):
            d=['appendix_example','two_expert_mix'][i//3];r=[1,5,20][i%3]
            a=np.vstack(list(p.map(run,[(20261299+100*i+j,125,d,400,r*400) for j in range(8)])))
            sd=a[:,5].std(ddof=1)
            row=[d,r,*a.mean(0),sd,np.sqrt(a[:,6].mean())/sd,(a[:,7]>1).mean()]
            print(row,flush=True);w.writerow(row);out.flush()
