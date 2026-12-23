"""Independently check reported summaries, optimizer and a continuous score inversion."""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from run_experiments import simplex_power, root_inversion, draw_roots, N, U, RHO

HERE = Path(__file__).resolve().parent


def check(actual, expected):
    np.testing.assert_allclose(float(actual), expected, rtol=1e-11, atol=1e-12)


def check_coverage(row, field, indicator):
    p = indicator.mean()
    check(row[field], p)
    check(row[field + "_mcse"], np.sqrt(p*(1-p)/len(indicator)))


def check_mean(row, field, values):
    check(row[field], values.mean())
    check(row[field + "_mcse"], values.std(ddof=1)/np.sqrt(len(values)))


def verify_csv():
    regression = np.load(HERE / "regression_replicates.npz")
    estimates, covariance = regression["estimates"], regression["covariances"]
    truth, alpha = regression["truth"], regression["weights"]
    reps = len(estimates)
    assert reps >= 3000 and estimates.shape == (reps, 8, 2)
    assert covariance.shape == (reps, 8, 2, 2)
    assert np.isfinite(estimates).all() and np.isfinite(covariance).all()
    assert np.linalg.eigvalsh(covariance).min() > 0
    assert np.all(alpha >= -1e-12) and np.max(alpha.sum(axis=-1)) <= 1+1e-12
    diag = np.diagonal(covariance, axis1=2, axis2=3)
    width = 2 * norm.ppf(.975) * np.sqrt(diag)
    covered = np.abs(estimates-truth) <= width/2
    with (HERE / "regression.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    for i, row in enumerate(rows):
        assert int(row["replications"]) == reps
        for j in range(2):
            check_coverage(row, f"coverage_{j+1}", covered[:, i, j])
            check_mean(row, f"width_{j+1}", width[:, i, j])
            check_mean(row, f"bias_{j+1}", estimates[:, i, j]-truth[j])
            check_mean(row, f"estimated_variance_{j+1}", diag[:, i, j])
        check_coverage(row, "both_covered", covered[:, i].all(1))
        check(row["n_empirical_trace"], N*np.trace(np.cov(estimates[:, i].T)))
        deviation = estimates[:, i] - estimates[:, i].mean(0)
        check_mean(row, "n_empirical_trace", N*reps/(reps-1)*np.sum(deviation**2, axis=1))
        check_mean(row, "n_sandwich_trace", N*np.trace(covariance[:, i], axis1=1, axis2=2))
        if 2 <= i <= 5:
            power = alpha[:, i-2].sum(1)
            check_mean(row, "power", power)
            weight = np.divide(alpha[:, i-2, 0], power, out=np.full(reps, .5), where=power>0)
            check_mean(row, "expert1_weight", weight)

    records = np.load(HERE / "multiple_roots_replicates.npz")["records"]
    assert records.shape == (reps, 6) and np.isfinite(records).all()
    with (HERE / "multiple_roots.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    for row in rows:
        assert int(row["replications"]) == reps
        keep = np.abs(records[:, :2]) <= float(row["critical"])
        for field, indicator in (("root_minus_coverage", keep[:, 0]),
                                 ("root_plus_coverage", keep[:, 1]),
                                 ("both_coverage", keep.all(1)), ("either_missed", ~keep.all(1))):
            check_coverage(row, field, indicator)
        correlation = np.corrcoef(records[:, :2].T)[0, 1]
        check(row["score_correlation"], correlation)
        check(row["score_correlation_mcse"], (1-correlation**2)/np.sqrt(reps-3))
        for j, name in enumerate(("root_minus_weight", "root_plus_weight")):
            check_mean(row, name, (1+records[:, j+2])/2)
    check_mean(rows[0], "mean_set_length", records[:, 4])
    check_coverage(rows[0], "two_components", records[:, 5] == 2)


def verify_optimizer():
    rng = np.random.default_rng(12345)
    for _ in range(200):
        x = rng.normal(size=(10, 2))
        g = x.T @ x / 10 + .1*np.eye(2)
        c = rng.normal(size=2)

        def objective(a):
            return a @ g @ a - 2*c @ a

        result = minimize(objective, [.25, .25], jac=lambda a: 2*(g@a-c),
                          bounds=[(0, 1)]*2, constraints={"type": "ineq",
                          "fun": lambda a: 1-a.sum(), "jac": lambda a: -np.ones(2)},
                          method="SLSQP", options={"ftol": 1e-12})
        assert result.success
        np.testing.assert_allclose(objective(simplex_power(g, c)), result.fun, atol=1e-9)


def verify_inversion():
    # Independent direct variance/weight calculation and dense-grid length
    # for ten new draws, including points away from the true roots.
    rng = np.random.default_rng(12346)
    grid = np.linspace(-2, 2, 20001)
    for _ in range(10):
        s, l = draw_roots(rng, N)
        _, u = draw_roots(rng, U)
        critical = norm.ppf(.975)
        _, _, length, _ = root_inversion(s, l, u, critical)
        accepted = []
        for t in np.array_split(grid, 100):
            basis = np.vstack([np.ones(len(t)), t])
            y, fl, fu = s@basis, l@basis, u@basis
            c = ((y-y.mean(0))*(fl-fl.mean(0))).sum(0)/(N-1)
            d = fl.var(0, ddof=1) + RHO*fu.var(0, ddof=1)
            beta = np.clip(c/d, -1, 1)
            r, h = y-beta*fl, beta*fu
            score = t*t-1 + r.mean(0)+h.mean(0)
            se = np.sqrt(r.var(0, ddof=1)/N+h.var(0, ddof=1)/U)
            accepted.extend(np.abs(score) <= critical*se)
        np.testing.assert_allclose(sum(accepted)*.0002, length, atol=.0008)


if __name__ == "__main__":
    verify_csv()
    verify_optimizer()
    verify_inversion()
    print("Verified CSV summaries and MCSEs, 200 constrained optimizations, and 10 dense-grid inversions.")
