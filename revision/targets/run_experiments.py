"""Reproduce the two synthetic Monte Carlo experiments (NumPy/SciPy)."""
import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
N, U, NF, UF = 800, 4000, 160, 800
M, MU = N - NF, U - UF
RHO = M / MU
TRUTH = np.array([0.5, -0.5])
Z = norm.ppf(0.975)
METHODS = ("Full labelled", "Split labelled", "A=I", "A=Jinv",
           "A=e1Jinv", "A=e2Jinv", "Unrestricted projection", "Unrestricted oracle")


def centered(x):
    return x - x.mean(axis=0)


def cov(x):
    c = centered(x)
    return c.T @ c / (len(x) - 1)


def draw_regression(rng, size):
    group, s1, s2 = rng.choice([-1., 1.], size=(3, size))
    x = np.column_stack((3 * s1 * np.where(group == -1, 1., .25),
                         s2 * np.where(group == -1, .25, 1.)))
    signal = 2 * s1 * s2
    mean_linear = x @ TRUTH
    f = mean_linear[:, None] + signal[:, None] * (group[:, None] == [-1, 1])
    y = mean_linear + signal + .6 * rng.standard_normal(size)
    return x, y, f, signal


def simplex_power(gram, cross):
    """Minimize a'G a - 2 c'a over a>=0, sum(a)<=1, exactly on 2D faces."""
    interior = np.linalg.solve(gram, cross)
    a1 = np.clip(cross[0] / gram[0, 0], 0, 1)
    a2 = np.clip(cross[1] / gram[1, 1], 0, 1)
    edge = np.array([1., -1.])
    base = np.array([0., 1.])
    t = np.clip(edge @ (cross - gram @ base) / (edge @ gram @ edge), 0, 1)
    candidates = [np.zeros(2), np.array([a1, 0]), np.array([0, a2]), base + t * edge]
    if np.all(interior >= 0) and interior.sum() <= 1:
        candidates.append(interior)
    best = min(candidates, key=lambda a: a @ gram @ a - 2 * cross @ a)
    grad = gram @ best - cross
    # First-order optimality on the triangle, checked at every vertex.
    assert np.min((np.array([[0, 0], [1, 0], [0, 1]]) - best) @ grad) >= -1e-8
    return best


def sandwich(j, r, h=None):
    v = cov(r) / len(r)
    if h is not None:
        v += cov(h) / len(h)
    inverse = np.linalg.inv(j)
    return inverse @ v @ inverse.T


def labelled(x, y):
    j = x.T @ x / len(y)
    b = np.linalg.solve(j, (x * y[:, None]).mean(0))
    return b, sandwich(j, x * (y - x @ b)[:, None])


def score_features(x, f, pilot):
    return x[:, None, :] * (f - (x @ pilot)[:, None])[:, :, None]


def regression(rng):
    x, y, f, signal = draw_regression(rng, N)
    u, _, fu, su = draw_regression(rng, U)
    xp, yp = x[:NF], y[:NF]
    pilot, _ = labelled(xp, yp)
    jp = xp.T @ xp / NF
    ap = np.linalg.inv(jp)
    sl = centered(xp * (yp - xp @ pilot)[:, None])
    dl = score_features(xp, f[:NF], pilot)
    du = score_features(u[:UF], fu[:UF], pilot)
    dlc = centered(dl)
    duc = centered(du)
    xh, yh, fh = x[NF:], y[NF:], f[NF:]
    uh, fuh = u[UF:], fu[UF:]
    jl, ju = xh.T @ xh / M, uh.T @ uh / MU

    estimates = [labelled(x, y), labelled(xh, yh)]
    weights = []
    for a in (np.eye(2), ap, ap[:1], ap[1:]):
        s = sl @ a.T
        l, v = dlc @ a.T, duc @ a.T
        gram = np.einsum("nkd,njd->kj", l, l) / (NF - 1)
        gram += RHO * np.einsum("nkd,njd->kj", v, v) / (UF - 1)
        cross = np.einsum("nd,nkd->k", s, l) / (NF - 1)
        alpha = simplex_power(gram, cross)
        power = alpha.sum()
        weights.append(alpha)
        j = (1 - power) * jl + power * ju
        pred_l, pred_u = fh @ alpha, fuh @ alpha
        rhs = (xh * (yh - pred_l)[:, None]).mean(0) + (uh * pred_u[:, None]).mean(0)
        b = np.linalg.solve(j, rhs)
        r = xh * (yh - (1 - power) * (xh @ b) - pred_l)[:, None]
        h = uh * (pred_u - power * (uh @ b))[:, None]
        assert np.max(np.abs(r.mean(0) + h.mean(0))) < 1e-10
        estimates.append((b, sandwich(j, r, h)))

    # Full signed matrix projection onto the four pilot expert-score features.
    d = centered(dl.reshape(NF, 4))
    v = centered(du.reshape(UF, 4))
    gram = d.T @ d / (NF - 1) + RHO * v.T @ v / (UF - 1)
    coefficient = np.linalg.pinv(gram, rcond=1e-10) @ (d.T @ sl / (NF - 1))
    aug_l = score_features(xh, fh, pilot).reshape(M, 4) @ coefficient
    aug_u = score_features(uh, fuh, pilot).reshape(MU, 4) @ coefficient
    oracle_l = xh * signal[NF:, None] / (1 + RHO)
    oracle_u = uh * su[UF:, None] / (1 + RHO)
    for al, au in ((aug_l, aug_u), (oracle_l, oracle_u)):
        b = np.linalg.solve(jl, (xh * yh[:, None] - al).mean(0) + au.mean(0))
        r = xh * (yh - xh @ b)[:, None] - al
        assert np.max(np.abs(r.mean(0) + au.mean(0))) < 1e-10
        estimates.append((b, sandwich(jl, r, au)))
    return (np.array([e[0] for e in estimates]),
            np.array([e[1] for e in estimates]), np.array(weights))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_se(values):
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values)))


def coverage_se(values):
    p = float(np.mean(values))
    return p, float(np.sqrt(p * (1 - p) / len(values)))


def regression_mc(reps, seed):
    rng = np.random.default_rng(seed)
    estimates, covariances, weights = map(np.asarray, zip(*(regression(rng) for _ in range(reps))))
    assert np.isfinite(estimates).all() and np.isfinite(covariances).all()
    assert np.linalg.eigvalsh(covariances).min() > 0
    variances = np.diagonal(covariances, axis1=2, axis2=3)
    widths = 2 * Z * np.sqrt(variances)
    covered = np.abs(estimates - TRUTH) <= widths / 2
    rows = []
    for i, method in enumerate(METHODS):
        row = {"method": method, "replications": reps, "seed": seed, "n": N, "N": U,
               "n_fit": 0 if i == 0 else NF, "N_fit": 0 if i == 0 else UF}
        for j in range(2):
            for name, values, summary in (
                ("coverage", covered[:, i, j], coverage_se),
                ("width", widths[:, i, j], mean_se),
                ("bias", estimates[:, i, j] - TRUTH[j], mean_se),
                ("estimated_variance", variances[:, i, j], mean_se),
            ):
                row[f"{name}_{j+1}"], row[f"{name}_{j+1}_mcse"] = summary(values)
        row["both_covered"], row["both_covered_mcse"] = coverage_se(covered[:, i].all(1))
        diff = estimates[:, i] - estimates[:, i].mean(0)
        squared = N * np.sum(diff**2, axis=1)
        row["n_empirical_trace"], row["n_empirical_trace_mcse"] = mean_se(squared * reps / (reps - 1))
        row["n_sandwich_trace"], row["n_sandwich_trace_mcse"] = mean_se(N * variances[:, i].sum(1))
        if 2 <= i <= 5:
            alpha = weights[:, i-2]
            power = alpha.sum(1)
            for label, values in (("power", power), ("expert1_weight", np.divide(
                    alpha[:, 0], power, out=np.full(reps, .5), where=power > 0))):
                row[label], row[label + "_mcse"] = mean_se(values)
        else:
            for label in ("power", "expert1_weight"):
                row[label] = row[label + "_mcse"] = ""
        rows.append(row)
    write_csv(HERE / "regression.csv", rows)
    np.savez_compressed(HERE / "regression_replicates.npz", estimates=estimates,
                        covariances=covariances, weights=weights, truth=TRUTH)
    print("Regression complete", flush=True)


def draw_roots(rng, size):
    g, z = rng.choice([-1., 1.], size=(2, size))
    y = z + np.where(g == -1, .5, 1.) * rng.standard_normal(size)
    # Coefficients of the affine-in-theta random part of the score.
    basis = np.column_stack((np.full(size, .5), .5 * g))
    return basis * y[:, None], basis * (-g * z)[:, None]


def variance_polynomial(x, y=None):
    cx = centered(x)
    cy = cx if y is None else centered(y)
    gram = cx.T @ cy / (len(x) - 1)
    return np.array([gram[0, 0], gram[0, 1] + gram[1, 0], gram[1, 1]])


def real_roots(coefficients, lo, hi):
    roots = poly.polyroots(poly.polytrim(coefficients, tol=1e-14))
    return sorted(float(root.real) for root in roots
                  if abs(root.imag) < 1e-7 and lo < root.real < hi)


def root_inversion(s, l, u, critical):
    """Exact candidate refit and continuous inversion on [-2,2]."""
    a = variance_polynomial(s)
    c = variance_polynomial(s, l)
    d = variance_polynomial(l) + RHO * variance_polynomial(u)
    b = poly.polyadd([-1., 0., 1.], s.mean(0))
    h = u.mean(0) - l.mean(0)
    # d>0 everywhere, since feature covariance is positive definite.
    assert d[0] > 0 and d[0] * d[2] > d[1]**2 / 4

    def evaluate(theta):
        cv, dv = poly.polyval(theta, c), poly.polyval(theta, d)
        t = np.clip(cv / dv, -1., 1.)
        score = poly.polyval(theta, b) + t * poly.polyval(theta, h)
        variance = (poly.polyval(theta, a) - 2 * t * cv + t*t*dv) / N
        return score, variance, t

    # Split at clipping changes and solve the polynomial equality on each branch.
    boundaries = [-2.] + sorted(real_roots(c-d, -2, 2) + real_roots(c+d, -2, 2)) + [2.]
    pieces = []
    mul, add, sub = poly.polymul, poly.polyadd, poly.polysub
    k = critical**2 / N
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        mid = (lo + hi) / 2
        t = poly.polyval(mid, c) / poly.polyval(mid, d)
        if abs(t) <= 1:
            # [(b*d+c*h)^2 - k*(a*d-c^2)*d] <= 0.
            numerator = add(mul(b, d), mul(c, h))
            equation = sub(mul(numerator, numerator), k * mul(sub(mul(a, d), mul(c, c)), d))
        else:
            t = np.sign(t)
            numerator = add(b, t*h)
            equation = sub(mul(numerator, numerator), k*(a - 2*t*c + d))
        cuts = [lo] + real_roots(equation, lo, hi) + [hi]
        for left, right in zip(cuts[:-1], cuts[1:]):
            if poly.polyval((left + right)/2, equation) <= 0:
                if pieces and abs(left - pieces[-1][1]) < 1e-10:
                    pieces[-1][1] = right
                else:
                    pieces.append([left, right])

    points = np.array([-1., 1.])
    score, variance, t = evaluate(points)
    assert np.all(variance > 0)
    stats = score / np.sqrt(variance)
    keep = np.abs(stats) <= critical
    in_set = np.array([any(left <= value <= right for left, right in pieces) for value in points])
    assert np.array_equal(keep, in_set)
    # Check the actual sample-score and sample-variance formulas independently.
    w = np.stack([np.ones(2), points], axis=0)
    rectifier = s @ w - (l @ w)*t
    imputed = u @ w*t
    assert np.allclose(score, rectifier.mean(0) + imputed.mean(0), atol=1e-13)
    assert np.allclose(variance, rectifier.var(0, ddof=1)/N + imputed.var(0, ddof=1)/U)
    # Check the interval union at additional points, independent of polynomial branches.
    check = np.linspace(-2, 2, 101)
    g, v, _ = evaluate(check)
    accepted = np.abs(g) <= critical * np.sqrt(v)
    union = np.array([any(left <= value <= right for left, right in pieces) for value in check])
    assert np.array_equal(accepted, union)
    return stats, t, sum(right-left for left, right in pieces), len(pieces)


def root_mc(reps, seed):
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(reps):
        s, l = draw_roots(rng, N)
        _, u = draw_roots(rng, U)
        stats, t, length, components = root_inversion(s, l, u, Z)
        records.append(np.r_[stats, t, length, components])
    records = np.asarray(records)
    assert np.isfinite(records).all()
    rows = []
    for label, critical in (("Pointwise 95%", Z), ("Two-root Bonferroni", norm.ppf(.9875))):
        keep = np.abs(records[:, :2]) <= critical
        row = {"method": label, "replications": reps, "seed": seed, "n": N, "N": U,
               "critical": critical}
        for name, value in (("root_minus_coverage", keep[:, 0]), ("root_plus_coverage", keep[:, 1]),
                            ("both_coverage", keep.all(1)), ("either_missed", ~keep.all(1))):
            row[name], row[name+"_mcse"] = coverage_se(value)
        row["score_correlation"] = np.corrcoef(records[:, :2].T)[0, 1]
        row["score_correlation_mcse"] = (1-row["score_correlation"]**2)/np.sqrt(reps-3)
        row["mean_set_length"], row["mean_set_length_mcse"] = mean_se(records[:, 4]) if label.startswith("Pointwise") else ("", "")
        row["two_components"], row["two_components_mcse"] = coverage_se(records[:, 5] == 2) if label.startswith("Pointwise") else ("", "")
        for j, name in enumerate(("root_minus_weight", "root_plus_weight")):
            row[name], row[name+"_mcse"] = mean_se((records[:, j+2]+1)/2)
        rows.append(row)
    write_csv(HERE / "multiple_roots.csv", rows)
    np.savez_compressed(HERE / "multiple_roots_replicates.npz", records=records)
    print("Multiple roots complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=4000)
    parser.add_argument("--regression-seed", type=int, default=2026121901)
    parser.add_argument("--roots-seed", type=int, default=2026121902)
    args = parser.parse_args()
    regression_mc(args.repetitions, args.regression_seed)
    root_mc(args.repetitions, args.roots_seed)
