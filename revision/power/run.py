"""Paired comparison, same model, sample sizes and seeds as manuscript."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import original as ref

# Keep the original softmax optimization, profile or fix the power, and
# solve the one-dimensional constant quadratic exactly when power is fixed.
source = Path(__file__).with_name("original.py").read_text()
start = source.index("def fit_gate_2expert(")
end = source.index("def solve_z_and_sandwich", start)
fit_source = source[start:end]
fit_source = fit_source.replace("off_l, off_u, rho):", "off_l, off_u, rho, tune=True):")
fit_source = fit_source.replace("lam = float(np.clip(cov_sw / curv, 0.0, 1.0)) if curv > 0.0 else 0.0", "lam = (float(np.clip(cov_sw / curv, 0.0, 1.0)) if curv > 0.0 else 0.0) if tune else 1.0")
# For fixed power, reconstruct exact quadratic using endpoints and midpoint.
start = fit_source.index("    grid = np.linspace")
end = fit_source.index("    def const_pred", start)
block = fit_source[start:end]
fixed = """    if not tune:
        v0, _ = const_eval(0.0)
        vh, _ = const_eval(0.5)
        v1, _ = const_eval(1.0)
        quad = 2.0 * (v0 + v1 - 2.0 * vh)
        linear = v1 - v0 - quad
        best_w1 = float(np.clip(-linear / (2.0 * quad), 0.0, 1.0)) if quad > 1e-12 else float(v1 < v0)
        best_cval, best_clam = const_eval(best_w1)
    else:
"""
fit_source = fit_source[:start] + fixed + "".join("    " + line if line.strip() else line for line in block.splitlines(keepends=True)) + fit_source[end:]
fit_source = fit_source.replace("if 0.0 < best_cval:", "if tune and 0.0 < best_cval:").replace("if 0.0 < best_gval:", "if tune and 0.0 < best_gval:")
namespace = {"np": np, "centered": ref.centered, "expit": ref.expit}
exec(fit_source, namespace)
fit = namespace["fit_gate_2expert"]

DESIGNS = [
    ("mean", "smooth", 400, 2000, 0.0),
    ("mean", "sharp", 400, 2000, 0.0),
    ("mean", "homogeneous", 400, 2000, 0.0),
    ("mean", "shared", 400, 400, 0.0),
    ("mean", "shared", 400, 2000, 0.0),
    ("mean", "shared", 400, 8000, 0.0),
    ("linear slope", "smooth", 400, 2000, .5),
    ("linear slope", "sharp", 400, 2000, .5),
    ("linear slope", "homogeneous", 400, 2000, .5),
    ("linear slope", "shared", 400, 2000, .5),
    ("logistic slope", "smooth", 800, 4000, ref.binary_truth()),
    ("logistic slope", "homogeneous", 800, 4000, ref.binary_truth()),
]
METHODS = ("Labelled-only", "Constant", "Gated", "Constant++", "Gated++", "Global signed")
def job(args):
    idx, stream, reps = args
    task, scenario, n, N, truth = DESIGNS[idx]
    rng = np.random.default_rng(20261219 + idx * 100 + stream)
    binary = task == "logistic slope"
    target = 0 if task == "mean" else 1
    result = np.empty((reps, len(METHODS), 4))
    for i in range(reps):
        rl,y,fl = ref.draw(rng,n,scenario,binary)
        ru,_,fu = ref.draw(rng,N,scenario,binary)
        x = rl[:,:1] if target == 0 else rl
        xu = ru[:,:1] if target == 0 else ru
        b = ref.bernoulli_root(x,y) if binary else np.linalg.lstsq(x,y,rcond=None)[0]
        pl = ref.expit(x@b) if binary else x@b
        pu = ref.expit(xu@b) if binary else xu@b
        jac = (x.T*(pl*(1-pl)))@x/n if binary else x.T@x/n
        row = np.linalg.inv(jac)[target]
        ml,mu=x@row,xu@row
        args=(rl,ru,fl,fu,ml*(y-pl),ml,mu,-ml*pl,-mu*pu,n/N)
        result[i,0,:2] = ref.solve_z_and_sandwich(x,y,None,None,None,0.,binary,target)
        result[i,0,2:] = 0
        for t in (False,True):
            for k,(predict,power) in enumerate(fit(*args,tune=t)):
                f_l,f_u=predict(rl,fl),predict(ru,fu)
                j=1+int(t)*2+k
                result[i,j,:2]=ref.solve_z_and_sandwich(x,y,xu,f_l,f_u,power,binary,target)
                result[i,j,2]=power
                result[i,j,3]=(ml*(y-pl)-power*ml*(f_l-pl)).var(ddof=1)+(n/N)*(power*mu*(f_u-pu)).var(ddof=1)
        # Same signed constant prediction-scale fit as the main comparison.
        al=ref.centered(ml[:,None]*fl);au=ref.centered(mu[:,None]*fu)
        gram=al.T@al/(n-1)+(n/N)*au.T@au/(N-1)
        rhs=al.T@(ml*y)/(n-1)+(n/N)*au.T@(mu*pu)/(N-1)
        beta=np.linalg.pinv(gram,rcond=1e-10)@rhs
        result[i,5,:2]=ref.solve_z_and_sandwich(x,y,xu,fl@beta,fu@beta,1.,binary,target)
        result[i,5,2:]=[1.,np.nan]
    return idx,stream,result

def summarize(idx, rows, writer):
    task,scenario,n,N,truth=DESIGNS[idx]
    arr=np.concatenate([rows[k] for k in sorted(rows)])
    np.savez_compressed(f"design{idx:02}.npz",values=arr,truth=truth,methods=METHODS)
    widths=2*ref.Z975*np.sqrt(arr[:,:,1])
    covered=np.abs(arr[:,:,0]-truth)<=widths/2
    valid=np.isfinite(arr[:,:,0])&np.isfinite(widths)&(arr[:,:,1]>=0)
    for j,m in enumerate(METHODS):
        ok=valid[:,j]
        w=widths[ok,j];c=covered[ok,j]
        diff=widths[valid[:,2]&ok,j]-widths[valid[:,2]&ok,2]
        writer.writerow([idx,task,scenario,n,N,len(arr),m,ok.sum(),c.mean(),w.mean(),np.sqrt(arr[ok,j,1].mean())/arr[ok,j,0].std(ddof=1),arr[ok,j,0].mean()-truth,arr[ok,j,2].mean(),diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff))])
    print(idx,task,scenario, N//n, "width", np.round(np.nanmean(widths,axis=0),4), "coverage",np.round(covered.mean(axis=0),3),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reps-per-stream",type=int,default=250)
    parser.add_argument("--workers",type=int,default=8)
    cfg=parser.parse_args()
    with ProcessPoolExecutor(cfg.workers) as pool, open("comparison.csv","w") as f:
        writer=csv.writer(f)
        writer.writerow("id task scenario n N reps method valid coverage width se_sd bias mean_power paired_diff_vs_gated paired_mcse".split())
        # Complete each design in order, retaining each independent random stream.
        for idx in range(len(DESIGNS)):
            rows={}
            futures=[pool.submit(job,(idx,j,cfg.reps_per_stream)) for j in range(8)]
            for future in as_completed(futures):
                _,stream,res=future.result()
                rows[stream]=res
            summarize(idx,rows,writer)
            f.flush()
