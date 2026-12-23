"""Unsmoothed full-sample quantile test inversion (Algorithm 5 / Theorem 12) simulation.

Evaluates exact breakpoint test inversion for:
  1. The explicit Appendix B.6 benchmark: X ~ Unif[-1,1], Y = X + E, E ~ Unif[-0.5,0.5],
     f(X) = (X, 1), beta = (1, -b), b in [-0.25, 0.25] (21-point dictionary).
  2. A two-expert linear mixture for median inference: X1, X2 ~ Unif[-1,1],
     Y = X1 + X2 + E, f1 = X1 + 0.2*X2 + 0.15, f2 = 0.2*X1 + X2 - 0.15,
     convex dictionary w1 in {0, 0.05, ..., 1} (21 candidates).
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

Z975 = 1.959963984540054


def exact_quantile_ci_width_and_cov(y_l, preds_l, preds_u, q, rho, truth):
    """Exact breakpoint test inversion for Algorithm 5 over a finite candidate dictionary.

    preds_l: (M, n), preds_u: (M, N) where M is number of candidate predictors.
    Returns (covered_at_truth, total_interval_length).
    """
    n = len(y_l)
    N = preds_u.shape[1]
    M = preds_l.shape[0]

    # Exact check at theta = truth
    g_l0 = (y_l <= truth).astype(float) - q
    h_l0 = (preds_l <= truth).astype(float) - q
    h_u0 = (preds_u <= truth).astype(float) - q
    r_l0 = g_l0[None, :] - h_l0
    v_l0 = r_l0.var(axis=1, ddof=1)
    v_u0 = h_u0.var(axis=1, ddof=1)
    obj0 = v_l0 + rho * v_u0
    best0 = int(np.argmin(obj0))
    score0 = g_l0.mean() + h_u0[best0].mean() - h_l0[best0].mean()
    covered = abs(score0) <= Z975 * np.sqrt(obj0[best0] / n)

    # Exact interval length by sweeping sorted breakpoints inside a conservative
    # bracket around the sample median (where |p_y - q| can possibly be accepted).
    y_sorted = np.sort(y_l)
    pl_sorted = np.sort(preds_l, axis=1)
    pu_sorted = np.sort(preds_u, axis=1)
    # Conservative bracket: outside [lo_b, hi_b] the score is far from 0.
    lo_b = float(np.quantile(y_sorted, max(0.0, q - 0.25)))
    hi_b = float(np.quantile(y_sorted, min(1.0, q + 0.25)))
    y_in = y_sorted[(y_sorted >= lo_b) & (y_sorted <= hi_b)]
    pl_in = pl_sorted[(pl_sorted >= lo_b) & (pl_sorted <= hi_b)]
    pu_in = pu_sorted[(pu_sorted >= lo_b) & (pu_sorted <= hi_b)]
    all_pts = np.unique(np.concatenate([[lo_b, hi_b], y_in, pl_in, pu_in]))
    cell_widths = np.diff(all_pts)
    thetas = all_pts[:-1]

    # Precompute indicator counts at each theta:
    # g_sum(theta) = #{y_l <= theta}, h_l_sum(m, theta), h_u_sum(m, theta)
    # Also need #{y_l <= theta AND pred_l[m] <= theta} for Cov(G_theta, H_{theta,m})!
    # Notice: for binary I_A, I_B:
    # Var(I_A - I_B) = (n/(n-1)) * [ p_A + p_B - 2 p_AB - (p_A - p_B)^2 ]
    # where p_AB = #{max(y_l, pred_l[m]) <= theta} / n !!
    # THAT IS AN EXACT O(log n) FORMULA VIA searchsorted ON max(y_l, pred_l[m])!!
    max_yp_sorted = np.sort(np.maximum(y_l[None, :], preds_l), axis=1)

    total_len = 0.0
    chunk = 512
    for start in range(0, len(thetas), chunk):
        th = thetas[start : start + chunk]
        cw = cell_widths[start : start + chunk]
        p_y = np.searchsorted(y_sorted, th, side="right") / n  # (C,)
        # For each m in 0..M-1
        C = len(th)
        p_hl = np.empty((M, C))
        p_hu = np.empty((M, C))
        p_ab = np.empty((M, C))
        for m in range(M):
            p_hl[m] = np.searchsorted(pl_sorted[m], th, side="right") / n
            p_hu[m] = np.searchsorted(pu_sorted[m], th, side="right") / N
            p_ab[m] = np.searchsorted(max_yp_sorted[m], th, side="right") / n

        # Unbiased sample variances of binary/ternary variables:
        # r = I(Y<=th) - I(F<=th) in {-1, 0, 1}, E[r^2] = p_y + p_hl - 2*p_ab, E[r] = p_y - p_hl
        er2 = p_y[None, :] + p_hl - 2.0 * p_ab
        er = p_y[None, :] - p_hl
        v_l = (n / (n - 1.0)) * np.maximum(0.0, er2 - er ** 2)
        v_u = (N / (N - 1.0)) * np.maximum(0.0, p_hu * (1.0 - p_hu))
        obj = v_l + rho * v_u
        idx = np.argmin(obj, axis=0)
        cols = np.arange(C)
        best_obj = obj[idx, cols]
        score = (p_y - q) + (p_hu[idx, cols] - p_hl[idx, cols])
        acc = np.abs(score) <= Z975 * np.sqrt(best_obj / n)
        total_len += float(cw[acc].sum())

    return covered, total_len


def conv_quantile_ci(y_l, q, truth):
    n = len(y_l)
    g0 = (y_l <= truth).astype(float) - q
    v0 = g0.var(ddof=1)
    cov = abs(g0.mean()) <= Z975 * np.sqrt(v0 / n)

    y_sorted = np.sort(y_l)
    cw = np.diff(y_sorted)
    p_y = np.arange(1, n) / n
    v = (n / (n - 1.0)) * p_y * (1.0 - p_y)
    acc = np.abs(p_y - q) <= Z975 * np.sqrt(v / n)
    return cov, float(cw[acc].sum())


def run_chunk(args):
    seed, reps, design, n, N = args
    rng = np.random.default_rng(seed)
    q = 0.5
    truth = 0.0
    rho = n / N
    b_grid = np.linspace(-0.25, 0.25, 21)
    w_grid = np.linspace(0.0, 1.0, 21)

    # Methods: 0=Conventional, 1=Single expert 1, 2=Full-sample Algorithm 5
    covs = np.zeros((reps, 3))
    wids = np.zeros((reps, 3))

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

        covs[rep, 0], wids[rep, 0] = conv_quantile_ci(yl, q, truth)
        covs[rep, 1], wids[rep, 1] = exact_quantile_ci_width_and_cov(yl, s_l, s_u, q, rho, truth)
        covs[rep, 2], wids[rep, 2] = exact_quantile_ci_width_and_cov(yl, preds_l, preds_u, q, rho, truth)

    return covs, wids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("unsmoothed_quantile_results.csv"))
    args = parser.parse_args()

    configs = [
        ("appendix_example", 400, 400),
        ("appendix_example", 400, 2000),
        ("appendix_example", 400, 8000),
        ("two_expert_mix", 400, 400),
        ("two_expert_mix", 400, 2000),
        ("two_expert_mix", 400, 8000),
    ]
    method_names = ("Labelled only", "Single expert PPI", "Full-sample Quantile MOE-PPI")

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, (design, n, N) in enumerate(configs):
            per_w = args.repetitions // args.workers
            rem = args.repetitions % args.workers
            chunks = []
            for w in range(args.workers):
                cnt = per_w + (1 if w < rem else 0)
                if cnt > 0:
                    chunks.append((20261299 + idx * 100 + w, cnt, design, n, N))
            results = list(pool.map(run_chunk, chunks))
            covs = np.vstack([r[0] for r in results])
            wids = np.vstack([r[1] for r in results])
            cm = covs.mean(axis=0)
            wm = wids.mean(axis=0)
            for i, m in enumerate(method_names):
                rows.append([
                    design, n, N, args.repetitions, m,
                    f"{cm[i]:.4f}", f"{wm[i]:.4f}",
                    f"{np.sqrt(cm[i]*(1-cm[i])/args.repetitions):.4f}",
                ])
            print(
                f"{design:16} N/n={N//n:2d} | "
                f"Conv={cm[0]:.3f}/{wm[0]:.3f} | "
                f"Single={cm[1]:.3f}/{wm[1]:.3f} | "
                f"Alg5={cm[2]:.3f}/{wm[2]:.3f}",
                flush=True,
            )

    with args.output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "n", "N", "replications", "method", "coverage", "width", "coverage_mcse"])
        w.writerows(rows)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
