"""Audit the existing split-sample linear-slope intervals."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm

from gated_simulation import draw, fit_gate, replicate

ROOT = Path(__file__).resolve().parent
Z = norm.ppf(.975)
TRUTH = np.array([0., .5])
METHODS = ("Constant simplex", "Gated MOE-PPI")
VARIANCES = ("sandwich", "HC2", "HC3", "true_score", "conditional_oracle", "expected_sandwich")


def fit(rng, n, N, scenario):
    x_all, y_all, fl_all = draw(rng, n, scenario, 2)
    xu_all, _, fu_all = draw(rng, N, scenario, 2)
    nfit, Nfit = n // 5, N // 5
    xl, xu = x_all[:nfit], xu_all[:Nfit]
    yl, fl, fu = y_all[:nfit], fl_all[:nfit], fu_all[:Nfit]
    pilot = np.linalg.lstsq(xl, yl, rcond=None)[0]
    a = np.linalg.inv(xl.T @ xl / nfit)[1]
    ml, mu = xl @ a, xu @ a
    fitted_l, fitted_u = xl @ pilot, xu @ pilot
    rho = (n - nfit) / (N - Nfit)
    options, failures = fit_gate(xl, xu, fl, fu, ml * (yl - fitted_l),
                                 ml, mu, -ml * fitted_l, -mu * fitted_u, rho)
    held = (x_all[nfit:], y_all[nfit:], fl_all[nfit:], xu_all[Nfit:], fu_all[Nfit:])
    return held, options[1:], failures


def evaluate(held, option, scenario):
    xl, y, fl, xu, fu = held
    m, M = len(xl), len(xu)
    predict, lam = option
    pred_l, pred_u = predict(xl, fl), predict(xu, fu)
    j = (1 - lam) * (xl.T @ xl / m) + lam * (xu.T @ xu / M)
    inv_j = np.linalg.inv(j)
    beta = inv_j @ ((xl * (y - lam * pred_l)[:, None]).mean(0)
                    + lam * (xu * pred_u[:, None]).mean(0))
    w_l, w_u = xl @ inv_j[1], xu @ inv_j[1]
    r = y - lam * pred_l - (1-lam) * (xl @ beta)
    h = lam * (pred_u - xu @ beta)
    r0 = y - lam * pred_l - (1-lam) * (xl @ TRUTH)
    h0 = lam * (pred_u - xu @ TRUTH)
    assert np.linalg.norm((xl*r[:, None]).mean(0)+(xu*h[:, None]).mean(0)) < 1e-10

    # Read 2*pi-1 from the fixed gate on artificial expert predictions [1, -1].
    amplitude_l = predict(xl, np.column_stack((np.ones(m), -np.ones(m))))
    amplitude_u = predict(xu, np.column_stack((np.ones(M), -np.ones(M))))
    if scenario == "homogeneous":
        expert_l = amplitude_l
        expert_u = amplitude_u
        shared_var = 0.
    else:
        expert_l = amplitude_l * np.tanh(4 * xl[:, 1])
        expert_u = amplitude_u * np.tanh(4 * xu[:, 1])
        shared_var = .9**2
    # True innovation variances conditional on the held-out covariate T and the gate.
    # U, Z and the outcome noise are independent across both samples and independent of T.
    q_l = (1-lam)**2 * shared_var + (1-lam*expert_l)**2 + .6**2/3
    q_u = lam**2 * (shared_var + expert_u**2)
    cov_beta = inv_j @ ((xl.T*q_l)@xl/m**2+(xu.T*q_u)@xu/M**2) @ inv_j
    exact = cov_beta[1,1]
    direct = (w_l**2 @ q_l)/m**2 + (w_u**2 @ q_u)/M**2
    assert np.isclose(exact, direct)

    estimates = np.zeros(len(VARIANCES))
    estimates[4] = exact
    for design, w, fitted, raw, q, c, size in (
            (xl, w_l, r, r0, q_l, 1-lam, m), (xu, w_u, h, h0, q_u, lam, M)):
        lev = np.sum((design @ inv_j)*design, axis=1)/size
        estimates[0] += np.var(w * fitted, ddof=1)/size
        estimates[1] += np.var(w * fitted/np.sqrt(1-c*lev), ddof=1)/size
        estimates[2] += np.var(w * fitted/(1-c*lev), ddof=1)/size
        estimates[3] += np.var(w * raw, ddof=1)/size
        cov_with_beta = (design @ inv_j) * (q/size)[:, None]
        diag_fitted = q + c*c*np.sum((design @ cov_beta)*design, axis=1) \
            - 2*c*np.sum(cov_with_beta*design, axis=1)
        total_direction = design.T @ w
        total_var = w**2 @ q + c*c * (total_direction @ cov_beta @ total_direction) \
            - 2*c * ((w @ cov_with_beta) @ total_direction)
        estimates[5] += (w**2 @ diag_fitted-total_var/size)/(size-1)/size
    return np.r_[beta[1]-.5, lam, estimates]


def exact_old_run():
    rng = np.random.default_rng(20261215)
    designs = [(task, regime, 400, 2000, 2)
               for task in ("mean", "linear slope") for regime in ("smooth", "homogeneous", "sharp")]
    designs += [("mean", "smooth", 400, 400*ratio, k) for ratio in (1, 5, 20)
                for k in (2, 5, 10) if (ratio, k) != (5, 2)]
    designs += [("logistic slope", regime, 800, 4000, 2) for regime in ("smooth", "homogeneous")]
    designs += [("mean", "shared", 400, 400 * ratio, 2) for ratio in (1, 5, 20)]
    for task, scenario, n, N, k in designs:
        for _ in range(600):
            draw(rng, n, scenario, k, binary=task == "logistic slope")
            draw(rng, N, scenario, k, binary=task == "logistic slope")
    checkpoint = rng.bit_generator.state
    vals = np.asarray([one(rng, 400, "shared") for _ in range(600)])
    rng.bit_generator.state = checkpoint
    old = np.asarray([replicate(rng, 400, 2000, "shared", 2, "linear slope")[0]
                      for _ in range(3)])
    np.testing.assert_allclose(vals[:3, :, 0]+.5, old[:, [3,5], 0], rtol=1e-12)
    np.testing.assert_allclose(vals[:3, :, 2], old[:, [3,5], 1], rtol=1e-12)
    assert (np.abs(vals[:,1,0]) <= Z * np.sqrt(vals[:,1,2])).sum() == 561
    return ("original", "shared", 400, vals)


def one(rng, n, scenario):
    held, options, failures = fit(rng, n, 5*n, scenario)
    assert not any(failures)
    return np.asarray([evaluate(held, option, scenario) for option in options])


def worker(payload):
    n, scenario, batch, count = payload
    rng = np.random.default_rng(np.random.SeedSequence([20261216, n, int(scenario=="shared"), batch]))
    vals = np.asarray([one(rng, n, scenario) for _ in range(count)])
    return n, scenario, batch, vals


def row_results(run, scenario, n, data):
    for i, method in enumerate(METHODS):
        error, lam = data[:, i, :2].T
        empirical_var = error.var(ddof=1)
        for j, variance in enumerate(VARIANCES):
            v = data[:,i,2+j]
            t = error/np.sqrt(v)
            successes = int((np.abs(t) <= Z).sum())
            count = len(v)
            interval = binomtest(successes, count).proportion_ci(.95, "wilson")
            yield [run, scenario, n, 5*n, count, method, variance, successes, successes/count,
                   interval.low, interval.high, error.mean(), np.sqrt(empirical_var),
                   np.sqrt(v.mean()), np.sqrt(v.mean()/empirical_var),
                   np.sqrt(v.mean()/data[:,i,6].mean()), t.mean(), t.std(ddof=1),
                   *np.quantile(t,[.025,.975]), np.mean(t < -Z), np.mean(t>Z), lam.mean()]


def main(workers, quick=False):
    ns = [(200, "shared", 6000), (400, "shared", 12000), (800, "shared", 6000),
          (1600, "shared", 6000), (400, "homogeneous", 6000)]
    jobs = [(n, s, b, total//6 if not quick else 20) for n,s,total in ns for b in range(6)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        by_key = {(n,s): [] for n,s,_ in ns}
        for n, s, batch, vals in pool.map(worker,jobs,chunksize=1):
            by_key[n,s].append(vals)
            print(f"n={n} {s} batch {batch+1}/6: {len(vals)} complete",flush=True)
    results = [exact_old_run()] + [("independent",s,n,np.concatenate(by_key[n,s])) for n,s,_ in ns]
    np.savez_compressed(ROOT/("slope_coverage_smoke_replicates.npz" if quick else "slope_coverage_replicates.npz"),
                       **{f"{run}_{s}_{n}": data for run,s,n,data in results})
    with (ROOT/("slope_coverage_smoke.csv" if quick else "slope_coverage_results.csv")).open("w",newline="") as out:
        w=csv.writer(out)
        w.writerow(["run","scenario","n","N","reps","method","se","covered","coverage","ci_low","ci_high",
                    "bias","empirical_sd","rms_se","rms_se_over_sd","rms_se_over_exact","student_mean",
                    "student_sd","student_q025","student_q975","lower_tail","upper_tail","mean_lambda"])
        for run,s,n,data in results:
            w.writerows(row_results(run,s,n,data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    main(args.workers,args.quick)
