import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm

from gated_simulation import METHODS, binary_truth, replicate

ROOT = Path(__file__).resolve().parent
DESIGNS = [
    ("mean", "shared", 400, 400, 2),
    ("mean", "shared", 400, 8000, 2),
    ("mean", "smooth", 400, 400, 10),
    ("logistic slope", "smooth", 800, 4000, 2),
    ("logistic slope", "homogeneous", 800, 4000, 2),
    ("linear slope", "shared", 400, 2000, 2),
    ("linear slope", "homogeneous", 400, 2000, 2),
]


def batch(job):
    i, j = job
    task, scenario, n, N, k = DESIGNS[i]
    rng = np.random.default_rng(np.random.SeedSequence([20261217,i,j]))
    return i, j, np.asarray([replicate(rng, n, N, scenario, k, task)[0]
                             for _ in range(500)])


if __name__ == "__main__":
    jobs = [(i,j) for i in range(len(DESIGNS)) for j in range(6)]
    runs = {i:[] for i in range(len(DESIGNS))}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,j,replicates in pool.map(batch, jobs):
            runs[i].append(replicates)
            print(DESIGNS[i], j+1, flush=True)
    with (ROOT/"other_coverage_results.csv").open("w", newline="") as output:
        writer=csv.writer(output)
        writer.writerow(["task","scenario","n","N","experts","method","reps","covered","coverage",
                         "wilson_low","wilson_high","bias","emp_sd","rms_se","se_ratio","mean_width",
                         "left_tail","right_tail","nonfinite","abs_error_gt_2"])
        for i,(task,s,n,N,k) in enumerate(DESIGNS):
            arr=np.concatenate(runs[i])
            truth={"mean":0.,"linear slope":.5,"logistic slope":binary_truth()}[task]
            for j,method in enumerate(METHODS):
                error=arr[:,j,0]-truth
                se=np.sqrt(arr[:,j,1])
                eligible=np.isfinite(se)&np.isfinite(error)
                z=error[eligible]/se[eligible]
                cut=norm.ppf(.975)
                hit=(np.abs(z)<=cut).sum()
                ci=binomtest(hit,len(error)).proportion_ci(.95,"wilson")
                sd=error[eligible].std(ddof=1)
                rs=np.sqrt(np.mean(se[eligible]**2))
                writer.writerow([task,s,n,N,k,method,len(error),hit,hit/len(error),ci.low,ci.high,
                                 error[eligible].mean(),sd,rs,rs/sd,2*cut*se[eligible].mean(),
                                 (z < -cut).mean(),(z>cut).mean(),(~eligible).sum(),
                                 (np.abs(error[eligible])>2).sum()])
