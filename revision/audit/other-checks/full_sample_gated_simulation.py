"""Full-sample (Algorithm 2) vs Split-sample (Algorithm 3) Gated MOE-PPI simulations.

Pure-NumPy implementation using analytic gradients and projected BFGS with
Armijo backtracking, parallelized across CPU cores.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

Z975 = 1.959963984540054

METHODS = (
    "Labelled only (full)",
    "Split constant simplex",
    "Split gated MOE-PPI",
    "Full-sample constant simplex",
    "Full-sample gated MOE-PPI",
    "Full-sample interaction proj",
)


def expit(x):
    x = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


def draw(rng, size, scenario, binary=False):
    t = rng.uniform(-1.0, 1.0, size)
    z = rng.choice([-1.0, 1.0], size)
    routing = np.column_stack([np.ones(size), t])
    if scenario == "smooth" or scenario == "shared":
        switch = np.tanh(4.0 * t)
    elif scenario == "sharp":
        switch = np.sign(t)
    elif scenario == "homogeneous":
        switch = np.ones(size)
    else:
        raise ValueError(scenario)

    if binary:
        y = rng.binomial(1, expit(0.7 * t + 1.5 * z)).astype(float)
        f1 = expit(0.7 * t + 1.5 * switch * z)
        f2 = expit(0.7 * t - 1.5 * switch * z)
    else:
        signal = 0.5 * t
        if scenario == "shared":
            signal = signal + 0.9 * rng.choice([-1.0, 1.0], size)
        y = signal + z + rng.uniform(-0.6, 0.6, size)
        f1 = signal + switch * z
        f2 = signal - switch * z
    return routing, y, np.column_stack([f1, f2])


def centered(x):
    return x - x.mean(axis=0)


def binary_truth():
    t, w = np.polynomial.legendre.leggauss(100)
    x = np.column_stack([np.ones(len(t)), t])
    y = 0.5 * (expit(0.7 * t + 1.5) + expit(0.7 * t - 1.5))
    b = np.array([0.0, 0.5])
    for _ in range(30):
        p = expit(x @ b)
        grad = x.T @ (w * (p - y))
        jac = (x.T * (w * p * (1.0 - p))) @ x
        step = np.linalg.solve(jac, grad)
        b -= step
        if np.max(np.abs(step)) < 1e-12:
            break
    return float(b[1])


def bernoulli_root(x, y):
    theta = np.zeros(x.shape[1])
    for _ in range(25):
        prob = expit(x @ theta)
        jac = (x.T * np.maximum(prob * (1.0 - prob), 1e-8)) @ x / len(y)
        step = np.linalg.solve(jac + 1e-8 * np.eye(len(theta)), x.T @ (prob - y) / len(y))
        theta -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return theta


def fit_gate_2expert(xl, xu, fl, fu, s, ml, mu, off_l, off_u, rho):
    """Exact 1D search for constant simplex + multi-start projected BFGS for 2D softmax gate."""
    sc = centered(s)
    nl = len(sc)
    nu = len(mu)

    def profile(wl, wu, dl=None, du=None):
        wlc = centered(wl)
        wuc = centered(wu)
        cov_sw = np.dot(sc, wlc) / (nl - 1)
        curv = np.dot(wlc, wlc) / (nl - 1) + rho * np.dot(wuc, wuc) / (nu - 1)
        lam = float(np.clip(cov_sw / curv, 0.0, 1.0)) if curv > 0.0 else 0.0
        val = -2.0 * lam * cov_sw + (lam ** 2) * curv
        if dl is None:
            return val, lam
        grad = (
            2.0 * lam * ((lam * wlc - sc) @ centered(dl)) / (nl - 1)
            + 2.0 * rho * (lam ** 2) * (wuc @ centered(du)) / (nu - 1)
        )
        return val, grad

    # Constant simplex: w1 in [0, 1], w2 = 1 - w1
    def const_eval(w1):
        wl = ml * (w1 * fl[:, 0] + (1.0 - w1) * fl[:, 1]) + off_l
        wu = mu * (w1 * fu[:, 0] + (1.0 - w1) * fu[:, 1]) + off_u
        return profile(wl, wu)

    grid = np.linspace(0.0, 1.0, 41)
    best_w1 = 0.5
    best_cval, best_clam = const_eval(0.5)
    for w1 in grid:
        v, l = const_eval(w1)
        if v < best_cval:
            best_cval, best_clam, best_w1 = v, l, w1
    # Golden-section refinement around best_w1
    lo = max(0.0, best_w1 - 0.025)
    hi = min(1.0, best_w1 + 0.025)
    phi = 0.5 * (np.sqrt(5.0) - 1.0)
    for _ in range(25):
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        v1, l1 = const_eval(c1)
        v2, l2 = const_eval(c2)
        if v1 < v2:
            hi = c2
            if v1 < best_cval:
                best_cval, best_clam, best_w1 = v1, l1, c1
        else:
            lo = c1
            if v2 < best_cval:
                best_cval, best_clam, best_w1 = v2, l2, c2

    def const_pred(route, fmat, w1=best_w1):
        return w1 * fmat[:, 0] + (1.0 - w1) * fmat[:, 1]

    # Softmax gate: a in [-8, 8]^2, pi1 = expit(route @ a)
    diff_fl = fl[:, 0] - fl[:, 1]
    diff_fu = fu[:, 0] - fu[:, 1]

    def local_eval(a, need_grad=False):
        p1l = expit(xl @ a)
        p1u = expit(xu @ a)
        mix_l = p1l * fl[:, 0] + (1.0 - p1l) * fl[:, 1]
        mix_u = p1u * fu[:, 0] + (1.0 - p1u) * fu[:, 1]
        wl = ml * mix_l + off_l
        wu = mu * mix_u + off_u
        if not need_grad:
            return profile(wl, wu)
        dl = (ml * p1l * (1.0 - p1l) * diff_fl)[:, None] * xl
        du = (mu * p1u * (1.0 - p1u) * diff_fu)[:, None] * xu
        return profile(wl, wu, dl, du)

    best_gval, best_glam = best_cval, best_clam
    best_gpred = const_pred

    starts = [
        np.array([0.0, 0.0]),
        np.array([0.0, 3.0]),
        np.array([0.0, -3.0]),
        np.array([0.0, 6.0]),
        np.array([0.0, -6.0]),
    ]
    for a0 in starts:
        a = a0.copy()
        H = np.eye(2)
        val, grad = local_eval(a, True)
        for _ in range(40):
            # Projected gradient norm check
            pg = np.where((a <= -8.0) & (grad > 0.0), 0.0,
                 np.where((a >= 8.0) & (grad < 0.0), 0.0, grad))
            if np.linalg.norm(pg) < 1e-8:
                break
            direction = -H @ grad
            if np.dot(direction, grad) >= -1e-12:
                direction = -grad
                H = np.eye(2)
            step = 1.0
            improved = False
            for _ls in range(15):
                cand = np.clip(a + step * direction, -8.0, 8.0)
                cval, _ = local_eval(cand, False)
                if cval <= val + 1e-4 * np.dot(grad, cand - a):
                    improved = True
                    break
                step *= 0.5
            if not improved:
                break
            cval, cgrad = local_eval(cand, True)
            s_vec = cand - a
            y_vec = cgrad - grad
            sy = float(np.dot(s_vec, y_vec))
            if sy > 1e-12:
                rho_b = 1.0 / sy
                I2 = np.eye(2)
                H = (I2 - rho_b * np.outer(s_vec, y_vec)) @ H @ (I2 - rho_b * np.outer(y_vec, s_vec)) + rho_b * np.outer(s_vec, s_vec)
            a, val, grad = cand, cval, cgrad

        val_f, lam_f = local_eval(a, False)
        if val_f < best_gval:
            best_gval, best_glam = val_f, lam_f
            a_opt = a.copy()

            def best_gpred(route, fmat, params=a_opt):
                p1 = expit(route @ params)
                return p1 * fmat[:, 0] + (1.0 - p1) * fmat[:, 1]

    # Check labelled-only (lambda=0, val=0.0)
    if 0.0 < best_cval:
        best_cval, best_clam = 0.0, 0.0
    if 0.0 < best_gval:
        best_gval, best_glam = 0.0, 0.0

    return (const_pred, best_clam), (best_gpred, best_glam)


def solve_z_and_sandwich(design, outcome, ux, pred_l, pred_u, power, binary, target):
    if ux is None:
        ux = design
        pred_l = np.zeros(len(design))
        pred_u = np.zeros(len(ux))
    if binary:
        b = bernoulli_root(design, outcome)
        for _ in range(25):
            pl = expit(design @ b)
            pu = expit(ux @ b)
            r = design * (outcome - (1.0 - power) * pl - power * pred_l)[:, None]
            h = power * ux * (pred_u - pu)[:, None]
            j = (
                (1.0 - power) * (design.T * (pl * (1.0 - pl))) @ design / len(design)
                + power * (ux.T * (pu * (1.0 - pu))) @ ux / len(ux)
            )
            step = np.linalg.solve(j + 1e-8 * np.eye(len(b)), r.mean(0) + h.mean(0))
            b += step
            if np.max(np.abs(step)) < 1e-9:
                break
        pl = expit(design @ b)
        pu = expit(ux @ b)
        r = design * (outcome - (1.0 - power) * pl - power * pred_l)[:, None]
        h = power * ux * (pred_u - pu)[:, None]
        j = (
            (1.0 - power) * (design.T * (pl * (1.0 - pl))) @ design / len(design)
            + power * (ux.T * (pu * (1.0 - pu))) @ ux / len(ux)
        )
    else:
        j = (1.0 - power) * (design.T @ design / len(design)) + power * (ux.T @ ux / len(ux))
        rhs = (design * (outcome - power * pred_l)[:, None]).mean(0) + power * (ux * pred_u[:, None]).mean(0)
        b = np.linalg.solve(j, rhs)
        pl = design @ b
        pu = ux @ b
        r = design * (outcome - (1.0 - power) * pl - power * pred_l)[:, None]
        h = power * ux * (pred_u - pu)[:, None]
    av = np.linalg.inv(j)[target]
    var = (r @ av).var(ddof=1) / len(design) + (h @ av).var(ddof=1) / len(ux)
    return float(b[target]), float(var)


def fit_and_infer_full_projection(x, y, xu_model, rl, ru, fl, fu, pilot, rho, binary, target):
    def make_dict(design, route, fmat, pred):
        base = (design[:, :, None] * (fmat - pred[:, None])[:, None, :]).reshape(len(design), -1)
        t = route[:, 1:]
        return np.concatenate([base, base * t], axis=1)

    mu_l = expit(x @ pilot) if binary else x @ pilot
    mu_u = expit(xu_model @ pilot) if binary else xu_model @ pilot
    dl = centered(make_dict(x, rl, fl, mu_l))
    du = centered(make_dict(xu_model, ru, fu, mu_u))
    gram = dl.T @ dl / (len(x) - 1) + rho * (du.T @ du) / (len(xu_model) - 1)
    score = x * (y - mu_l)[:, None]
    beta = np.linalg.pinv(gram, rcond=1e-8) @ (dl.T @ centered(score) / (len(x) - 1))

    aug_l = make_dict(x, rl, fl, mu_l) @ beta
    aug_u = make_dict(xu_model, ru, fu, mu_u) @ beta
    shift = aug_u.mean(0) - aug_l.mean(0)

    if binary:
        est = bernoulli_root(x, y)
        for _ in range(25):
            prob = expit(x @ est)
            jac = (x.T * (prob * (1.0 - prob))) @ x / len(x)
            step = np.linalg.solve(jac + 1e-8 * np.eye(len(est)), (x * (y - prob)[:, None]).mean(0) + shift)
            est += step
            if np.max(np.abs(step)) < 1e-9:
                break
        fitted = expit(x @ est)
        jac = (x.T * (fitted * (1.0 - fitted))) @ x / len(x)
    else:
        jac = x.T @ x / len(x)
        est = np.linalg.solve(jac, (x * y[:, None]).mean(0) + shift)
        fitted = x @ est
    av = np.linalg.inv(jac)[target]
    res = x * (y - fitted)[:, None] - aug_l
    var = (res @ av).var(ddof=1) / len(x) + (aug_u @ av).var(ddof=1) / len(xu_model)
    return float(est[target]), float(var)


def run_chunk(args):
    seed, reps, task, scenario, n, N, truth = args
    rng = np.random.default_rng(seed)
    binary = (task == "logistic slope")
    target = 0 if task == "mean" else 1
    nfit, Nfit = n // 5, N // 5

    pts = np.zeros((reps, len(METHODS)))
    vrs = np.zeros((reps, len(METHODS)))

    for rep in range(reps):
        rl, y, fl = draw(rng, n, scenario, binary)
        ru, _, fu = draw(rng, N, scenario, binary)
        x = np.ones((n, 1)) if task == "mean" else rl
        xu_model = np.ones((N, 1)) if task == "mean" else ru

        # 0. Labelled only (full)
        pts[rep, 0], vrs[rep, 0] = solve_z_and_sandwich(x, y, None, None, None, 0.0, binary, target)

        # 1 & 2. Split-sample (20% fit / 80% infer)
        rho_sp = (n - nfit) / (N - Nfit)
        xl_f, yl_f, fl_f, rl_f = x[:nfit], y[:nfit], fl[:nfit], rl[:nfit]
        xu_f, fu_f, ru_f = xu_model[:Nfit], fu[:Nfit], ru[:Nfit]
        pilot_sp = bernoulli_root(xl_f, yl_f) if binary else np.linalg.lstsq(xl_f, yl_f, rcond=None)[0]
        mul_sp = expit(xl_f @ pilot_sp) if binary else xl_f @ pilot_sp
        muu_sp = expit(xu_f @ pilot_sp) if binary else xu_f @ pilot_sp
        pl_sp = mul_sp * (1.0 - mul_sp) if binary else np.ones(len(xl_f))
        jac_sp = (xl_f.T * pl_sp) @ xl_f / len(xl_f)
        a_sp = np.linalg.inv(jac_sp)[target]
        ml_sp, mu_sp = xl_f @ a_sp, xu_f @ a_sp
        s_sp = ml_sp * (yl_f - mul_sp)
        (c_sp, cl_sp), (g_sp, gl_sp) = fit_gate_2expert(
            rl_f, ru_f, fl_f, fu_f, s_sp, ml_sp, mu_sp, -ml_sp * mul_sp, -mu_sp * muu_sp, rho_sp
        )
        pts[rep, 1], vrs[rep, 1] = solve_z_and_sandwich(
            x[nfit:], y[nfit:], xu_model[Nfit:],
            c_sp(rl[nfit:], fl[nfit:]), c_sp(ru[Nfit:], fu[Nfit:]), cl_sp, binary, target
        )
        pts[rep, 2], vrs[rep, 2] = solve_z_and_sandwich(
            x[nfit:], y[nfit:], xu_model[Nfit:],
            g_sp(rl[nfit:], fl[nfit:]), g_sp(ru[Nfit:], fu[Nfit:]), gl_sp, binary, target
        )

        # 3, 4, 5. Full-sample (Algorithm 2: fit and infer on all n and N)
        rho_full = n / N
        pilot_full = bernoulli_root(x, y) if binary else np.linalg.lstsq(x, y, rcond=None)[0]
        mul_full = expit(x @ pilot_full) if binary else x @ pilot_full
        muu_full = expit(xu_model @ pilot_full) if binary else xu_model @ pilot_full
        pl_full = mul_full * (1.0 - mul_full) if binary else np.ones(n)
        jac_full = (x.T * pl_full) @ x / n
        a_full = np.linalg.inv(jac_full)[target]
        ml_full, mu_full = x @ a_full, xu_model @ a_full
        s_full = ml_full * (y - mul_full)
        (c_full, cl_full), (g_full, gl_full) = fit_gate_2expert(
            rl, ru, fl, fu, s_full, ml_full, mu_full, -ml_full * mul_full, -mu_full * muu_full, rho_full
        )
        pts[rep, 3], vrs[rep, 3] = solve_z_and_sandwich(
            x, y, xu_model, c_full(rl, fl), c_full(ru, fu), cl_full, binary, target
        )
        pts[rep, 4], vrs[rep, 4] = solve_z_and_sandwich(
            x, y, xu_model, g_full(rl, fl), g_full(ru, fu), gl_full, binary, target
        )
        pts[rep, 5], vrs[rep, 5] = fit_and_infer_full_projection(
            x, y, xu_model, rl, ru, fl, fu, pilot_full, rho_full, binary, target
        )

    return pts, vrs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("full_sample_gated_results.csv"))
    args = parser.parse_args()

    b_truth = binary_truth()
    designs = [
        ("mean", "smooth", 400, 2000, 0.0),
        ("mean", "sharp", 400, 2000, 0.0),
        ("mean", "homogeneous", 400, 2000, 0.0),
        ("mean", "shared", 400, 400, 0.0),
        ("mean", "shared", 400, 2000, 0.0),
        ("mean", "shared", 400, 8000, 0.0),
        ("linear slope", "smooth", 400, 2000, 0.5),
        ("linear slope", "sharp", 400, 2000, 0.5),
        ("linear slope", "homogeneous", 400, 2000, 0.5),
        ("linear slope", "shared", 400, 2000, 0.5),
        ("logistic slope", "smooth", 800, 4000, b_truth),
        ("logistic slope", "homogeneous", 800, 4000, b_truth),
    ]

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for d_idx, (task, scenario, n, N, truth) in enumerate(designs):
            per_w = args.repetitions // args.workers
            rem = args.repetitions % args.workers
            chunks = []
            for w in range(args.workers):
                cnt = per_w + (1 if w < rem else 0)
                if cnt > 0:
                    chunks.append((20261219 + d_idx * 100 + w, cnt, task, scenario, n, N, truth))
            results = list(pool.map(run_chunk, chunks))
            pts = np.vstack([r[0] for r in results])
            vrs = np.vstack([r[1] for r in results])
            hw = Z975 * np.sqrt(vrs)
            cov = (np.abs(pts - truth) <= hw).mean(axis=0)
            width = (2.0 * hw).mean(axis=0)
            emp_sd = pts.std(axis=0, ddof=1)
            rms_se = np.sqrt(vrs.mean(axis=0))
            for i, m in enumerate(METHODS):
                rows.append([
                    task, scenario, n, N, args.repetitions, m,
                    f"{cov[i]:.4f}", f"{width[i]:.4f}",
                    f"{rms_se[i] / emp_sd[i]:.4f}",
                    f"{np.sqrt(cov[i]*(1-cov[i])/args.repetitions):.4f}",
                ])
            print(
                f"{task:14} {scenario:11} N/n={N//n:2d} | "
                f"FullLab={cov[0]:.3f}/{width[0]:.3f} | "
                f"SplitGate={cov[2]:.3f}/{width[2]:.3f} | "
                f"FullGate={cov[4]:.3f}/{width[4]:.3f} (SE/SD={rms_se[4]/emp_sd[4]:.3f})",
                flush=True,
            )

    with args.output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "scenario", "n", "N", "replications", "method", "coverage", "width", "se_over_sd", "coverage_mcse"])
        w.writerows(rows)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
