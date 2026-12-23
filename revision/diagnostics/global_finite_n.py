"""Finite-N global linear-mixture mean comparison on a common label budget."""
import csv
from pathlib import Path

import numpy as np


def draw(rng, size):
    t = rng.uniform(-1.0, 1.0, size)
    z = rng.choice([-1.0, 1.0], size)
    u = rng.choice([-1.0, 1.0], size)
    signal = 0.5 * t + 0.9 * u
    y = signal + z + rng.uniform(-0.6, 0.6, size)
    switched = np.tanh(4 * t) * z
    return y, np.column_stack([signal + switched, signal - switched])


def covariance(x):
    centered = x - x.mean(axis=0)
    return centered.T @ centered / (len(x) - 1)


def interval(y, f, fu, beta):
    residual = y - f @ beta
    imputed = fu @ beta
    estimate = residual.mean() + imputed.mean()
    se = np.sqrt(residual.var(ddof=1) / len(y) + imputed.var(ddof=1) / len(fu))
    return estimate, se


def fit(gram, cross, threshold=0.01):
    if np.linalg.eigvalsh(gram)[0] < threshold:
        return np.zeros(len(cross))
    return np.linalg.solve(gram, cross)


def run(n=400, repeats=6000):
    records = []
    for ratio in (1, 5, 20):
        N = ratio * n
        rho = n / N
        rng = np.random.default_rng(np.random.SeedSequence([20261219, ratio]))
        methods = ("Labelled only", "Rectifier-only fit", "Full-variance fit")
        estimates = np.empty((repeats, len(methods), 2))
        for i in range(repeats):
            y, f = draw(rng, n)
            _, fu = draw(rng, N)
            g_l, g_u = covariance(f), covariance(fu)
            cross = (f - f.mean(axis=0)).T @ (y - y.mean()) / (n - 1)
            beta_rectifier = fit(g_l, cross)
            beta_full = fit(g_l + rho * g_u, cross)
            estimates[i, 0] = y.mean(), y.std(ddof=1) / np.sqrt(n)
            estimates[i, 1] = interval(y, f, fu, beta_rectifier)
            estimates[i, 2] = interval(y, f, fu, beta_full)
        for j, method in enumerate(methods):
            est, se = estimates[:, j].T
            coverage = (np.abs(est) <= 1.959963984540054 * se).mean()
            records.append(dict(n=n, N=N, repetitions=repeats, method=method,
                                coverage=coverage, width=2*1.959963984540054*se.mean(),
                                bias=est.mean(), empirical_sd=est.std(ddof=1),
                                rms_se=np.sqrt(np.mean(se**2))))
    return records


if __name__ == "__main__":
    records = run()
    output = Path(__file__).with_name("global_finite_n_results.csv")
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for row in records:
        print(row["N"] // row["n"], row["method"], f'{row["coverage"]:.4f}', f'{row["width"]:.4f}')

