"""Matched-budget Monte Carlo experiments for gated MOE-PPI."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import norm

METHODS = ("Labelled only (full)", "Labelled only (split)", "Single expert PPI++",
           "Constant simplex", "Signed global projection", "Gated MOE-PPI",
           "Interaction projection", "Gated rectifier-only", "Polynomial interaction projection")
RESULTS = ("coverage", "width", "bias", "empirical_variance", "mean_estimated_variance")


def draw(rng, size, scenario, experts, binary=False):
    t = rng.uniform(-1, 1, size)
    z = rng.choice([-1., 1.], size)
    routing = np.c_[np.ones(size), t]
    switch = {"smooth": np.tanh(4 * t), "sharp": np.sign(t),
              "homogeneous": np.ones(size), "shared": np.tanh(4 * t)}[scenario]
    if binary:
        from scipy.special import expit
        y = rng.binomial(1, expit(.7 * t + 1.5 * z))
        f = [expit(.7 * t + 1.5 * sign * switch * z) for sign in (1, -1)]
    else:
        signal = .5 * t
        if scenario == "shared":
            signal = signal + .9 * rng.choice([-1., 1.], size)
        y = signal + z + rng.uniform(-.6, .6, size)
        f = [signal + sign * switch * z for sign in (1, -1)]
    for j in range(experts - 2):
        if j % 3 == 0:
            f.append(f[0].copy())
        elif j % 3 == 1:
            f.append(.98 * f[1] + .02 * f[0])
        else:
            f.append(np.full(size, .5) if binary else .5 * t)
    return routing, y, np.column_stack(f)


def centered(x):
    return x - x.mean(axis=0)


def fit_gate(xl, xu, fl, fu, s, multiplier_l, multiplier_u, offset_l, offset_u, rho):
    """Optimize two-sample variances using analytic gradients."""
    k = fl.shape[1]
    s = centered(s)

    def profile(wl, wu, dl=None, du=None):
        wl, wu = centered(wl), centered(wu)
        covariance = np.dot(s, wl) / (len(s) - 1)
        curvature = np.dot(wl, wl) / (len(wl) - 1) + rho * np.dot(wu, wu) / (len(wu) - 1)
        power = np.clip(covariance / curvature, 0, 1) if curvature > 0 else 0.
        value = -2 * power * covariance + power**2 * curvature
        if dl is None:
            return value, power
        grad = (2 * power * ((power * wl - s) @ centered(dl)) / (len(wl) - 1)
                + 2 * rho * power**2 * (wu @ centered(du)) / (len(wu) - 1))
        return value, grad

    def constant(weights, gradient=False):
        dl, du = multiplier_l[:, None] * fl, multiplier_u[:, None] * fu
        return profile(dl @ weights + offset_l, du @ weights + offset_u,
                       dl if gradient else None, du if gradient else None)

    def local(parameters, gradient=False):
        def component(x, f, multiplier, offset):
            logits = np.c_[x @ parameters.reshape(k - 1, 2).T, np.zeros(len(x))]
            weights = softmax(logits, axis=1)
            mix = (weights * f).sum(axis=1)
            w = multiplier * mix + offset
            if not gradient:
                return w, None
            d = (multiplier[:, None] * weights[:, :-1] * (f[:, :-1] - mix[:, None]))
            return w, (d[:, :, None] * x[:, None, :]).reshape(len(x), -1)

        wl, dl = component(xl, fl, multiplier_l, offset_l)
        wu, du = component(xu, fu, multiplier_u, offset_u)
        return profile(wl, wu, dl, du)

    vertices = np.eye(k)
    single = min(vertices, key=lambda w: constant(w)[0])
    uniform = np.full(k, 1 / k)
    constant_fit = minimize(lambda w: constant(w, True), uniform, jac=True,
                            bounds=[(0, 1)] * k, method="SLSQP",
                            constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                         "jac": lambda w: np.ones(k)},
                            options={"maxiter": 60, "ftol": 1e-10})
    candidates = [uniform, single]
    failed = not constant_fit.success
    if constant_fit.success and abs(constant_fit.x.sum() - 1) < 1e-7:
        candidates.append(constant_fit.x)
    optimum = min(candidates, key=lambda w: constant(w)[0])

    def constant_predict(weights):
        return lambda x, f: f @ weights

    best_value, best_power = constant(optimum)
    best_predict = constant_predict(optimum)
    local_results = []
    local_converged = False
    starts = np.zeros((3, 2 * (k - 1)))
    starts[1, 1], starts[2, 1] = 3, -3
    for start in starts:
        result = minimize(lambda a: local(a, True), start, jac=True,
                          bounds=[(-8, 8)] * len(start), method="L-BFGS-B",
                          options={"maxiter": 90, "ftol": 1e-10})
        if np.all(np.isfinite(result.x)):
            local_results.append(result.x)
            local_converged |= bool(result.success)
    for candidate in local_results + list(starts):
        value, power = local(candidate)
        if value < best_value:
            best_value, best_power = value, power

            def best_predict(x, f, params=candidate.copy()):
                logits = np.c_[x @ params.reshape(k - 1, 2).T, np.zeros(len(x))]
                return (softmax(logits, axis=1) * f).sum(axis=1)

    return [(constant_predict(single), constant(single)[1]),
            (constant_predict(optimum), constant(optimum)[1]),
            (best_predict, best_power)], (failed, not local_converged)


def bernoulli_root(x, y):
    from scipy.special import expit
    theta = np.zeros(x.shape[1])
    for _ in range(25):
        prob = expit(x @ theta)
        jac = (x.T * np.maximum(prob * (1 - prob), 1e-8)) @ x / len(y)
        step = np.linalg.solve(jac + 1e-8 * np.eye(len(theta)), x.T @ (prob - y) / len(y))
        theta -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return theta


def binary_truth():
    from scipy.special import expit
    from numpy.polynomial.legendre import leggauss
    t, w = leggauss(100)
    x = np.c_[np.ones(len(t)), t]
    y = (expit(.7 * t + 1.5) + expit(.7 * t - 1.5)) / 2
    from scipy.optimize import root
    return root(lambda b: x.T @ (w * (expit(x @ b) - y)), [0., .5]).x[1]


def replicate(rng, n, N, scenario, k, task):
    from scipy.special import expit
    binary = task == "logistic slope"
    routing_l, y, f = draw(rng, n, scenario, k, binary)
    x = routing_l
    xu, _, fu = draw(rng, N, scenario, k, binary)
    if task == "mean":
        x = np.ones((n, 1))
        target = 0
    else:
        target = 1
    xu_model = xu[:, :x.shape[1]]
    nfit, Nfit = n // 5, N // 5
    m, M = n - nfit, N - Nfit
    rho = m / M
    xl, yl, fl = x[:nfit], y[:nfit], f[:nfit]
    xuf, fuf = xu_model[:Nfit], fu[:Nfit]
    t_l = routing_l[:nfit]
    t_u = xu[:Nfit]
    pilot = bernoulli_root(xl, yl) if binary else np.linalg.lstsq(xl, yl, rcond=None)[0]
    mu_l = expit(xl @ pilot) if binary else xl @ pilot
    mu_u = expit(xuf @ pilot) if binary else xuf @ pilot
    pl = mu_l * (1 - mu_l) if binary else np.ones(len(xl))
    jac = (xl.T * pl) @ xl / len(xl)
    a = np.linalg.inv(jac)[target]
    ml, mu = xl @ a, xuf @ a
    s = ml * (yl - mu_l)
    options, failed = fit_gate(t_l, t_u, fl, fuf, s, ml, mu, -ml * mu_l, -mu * mu_u, rho)

    rectifier_options, rectifier_failures = fit_gate(t_l, t_u, fl, fuf, s, ml, mu,
                                                     -ml * mu_l, -mu * mu_u, 0.)

    def dictionary(design, route, f_x, pred, interaction_degree):
        base = design[:, :, None] * (f_x - pred[:, None])[:, None, :]
        base = base.reshape(len(design), -1)
        t = route[:, 1:]
        return np.concatenate([base * t**degree for degree in range(interaction_degree + 1)], axis=1)

    def fit_projection(interaction_degree):
        dl = centered(dictionary(xl, t_l, fl, mu_l, interaction_degree))
        du = centered(dictionary(xuf, t_u, fuf, mu_u, interaction_degree))
        gram = dl.T @ dl / (nfit - 1) + rho * (du.T @ du) / (Nfit - 1)
        score = xl * (yl - mu_l)[:, None]
        beta = np.linalg.pinv(gram, rcond=1e-8) @ (dl.T @ centered(score) / (nfit - 1))
        return lambda design, route, f_x, pred: dictionary(design, route, f_x, pred, interaction_degree) @ beta

    global_projection = fit_projection(0)
    interaction_projection = fit_projection(1)
    polynomial_projection = fit_projection(3)

    def response_ci(design, outcome, ux=None, prediction_l=None, prediction_u=None, power=0.):
        if ux is None:
            ux = design
            prediction_l, prediction_u = np.zeros(len(design)), np.zeros(len(ux))
        if binary:
            b = bernoulli_root(design, outcome)
            for _ in range(20):
                p_l, p_u = expit(design @ b), expit(ux @ b)
                r = design * (outcome - (1-power)*p_l - power*prediction_l)[:, None]
                h = power * ux * (prediction_u - p_u)[:, None]
                j = ((1-power) * (design.T * (p_l*(1-p_l))) @ design / len(design)
                     + power * (ux.T * (p_u*(1-p_u))) @ ux / len(ux))
                step = np.linalg.solve(j + 1e-8 * np.eye(len(b)), r.mean(0) + h.mean(0))
                b += step
                if np.max(np.abs(step)) < 1e-9:
                    break
        else:
            j = (1-power) * (design.T @ design / len(design)) + power * (ux.T @ ux / len(ux))
            b = np.linalg.solve(j, (design * (outcome-power*prediction_l)[:, None]).mean(0)
                                + power * (ux * prediction_u[:, None]).mean(0))
            p_l, p_u = design @ b, ux @ b
            r = design * (outcome - (1-power)*p_l - power*prediction_l)[:, None]
            h = power * ux * (prediction_u - p_u)[:, None]
        av = np.linalg.inv(j)[target]
        var = (r @ av).var(ddof=1) / len(design) + (h @ av).var(ddof=1) / len(ux)
        return (b[target], var)

    estimates = [response_ci(x, y), response_ci(x[nfit:], y[nfit:])]
    for fun, power in options:
        estimates.append(response_ci(x[nfit:], y[nfit:], xu_model[Nfit:],
                                     fun(routing_l[nfit:], f[nfit:]), fun(xu[Nfit:], fu[Nfit:]), power))

    def projection_ci(fun):
        held_x, held_y, held_u = x[nfit:], y[nfit:], xu_model[Nfit:]
        mu_l_held, mu_u_held = held_x @ pilot, held_u @ pilot
        if binary:
            mu_l_held, mu_u_held = expit(mu_l_held), expit(mu_u_held)
        aug_l = fun(held_x, routing_l[nfit:], f[nfit:], mu_l_held)
        aug_u = fun(held_u, xu[Nfit:], fu[Nfit:], mu_u_held)
        shift = aug_u.mean(0) - aug_l.mean(0)
        if binary:
            estimate = bernoulli_root(held_x, held_y)
            for _ in range(20):
                prob = expit(held_x @ estimate)
                held_jac = (held_x.T * (prob * (1 - prob))) @ held_x / m
                step = np.linalg.solve(held_jac + 1e-8*np.eye(len(estimate)),
                                       (held_x * (held_y - prob)[:, None]).mean(0) + shift)
                estimate += step
                if np.max(np.abs(step)) < 1e-9:
                    break
            fitted = expit(held_x @ estimate)
            held_jac = (held_x.T * (fitted * (1 - fitted))) @ held_x / m
        else:
            held_jac = held_x.T @ held_x / m
            estimate = np.linalg.solve(held_jac, (held_x * held_y[:, None]).mean(0) + shift)
            fitted = held_x @ estimate
        contrast = np.linalg.inv(held_jac)[target]
        residual = held_x * (held_y - fitted)[:, None] - aug_l
        var = (residual @ contrast).var(ddof=1) / m + (aug_u @ contrast).var(ddof=1) / M
        return estimate[target], var

    estimates.insert(4, projection_ci(global_projection))
    estimates.append(projection_ci(interaction_projection))
    rectifier_predict, rectifier_power = rectifier_options[-1]
    estimates.append(response_ci(x[nfit:], y[nfit:], xu_model[Nfit:],
                                 rectifier_predict(routing_l[nfit:], f[nfit:]),
                                 rectifier_predict(xu[Nfit:], fu[Nfit:]), rectifier_power))
    estimates.append(projection_ci(polynomial_projection))
    return np.asarray(estimates), (*failed, *rectifier_failures)


def run(repetitions, output):
    rng = np.random.default_rng(20261215)
    designs = [(task, regime, 400, 2000, 2)
               for task in ("mean", "linear slope") for regime in ("smooth", "homogeneous", "sharp")]
    designs += [("mean", "smooth", 400, 400*ratio, k) for ratio in (1, 5, 20)
                for k in (2, 5, 10) if (ratio, k) != (5, 2)]
    designs += [("logistic slope", regime, 800, 4000, 2) for regime in ("smooth", "homogeneous")]
    designs += [("mean", "shared", 400, 400 * ratio, 2) for ratio in (1, 5, 20)]
    designs.append(("linear slope", "shared", 400, 2000, 2))
    header = ["task", "scenario", "n", "N", "experts", "replications", "method", *RESULTS,
              "coverage_mcse", "constant_optimizer_failures", "gate_all_starts_failed",
              "rectifier_constant_optimizer_failures", "rectifier_gate_all_starts_failed"]
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for task, scenario, n, N, k in designs:
            truth = {"mean": 0., "linear slope": .5, "logistic slope": binary_truth()}[task]
            values, failures = zip(*(replicate(rng, n, N, scenario, k, task)
                                      for _ in range(repetitions)))
            point, var = np.asarray(values).transpose(2, 0, 1)
            assert np.isfinite(point).all() and np.isfinite(var).all() and (var >= 0).all()
            hw = norm.ppf(.975) * np.sqrt(var)
            coverage = (np.abs(point - truth) <= hw).mean(axis=0)
            for i, method in enumerate(METHODS):
                writer.writerow([task, scenario, n, N, k, repetitions, method, coverage[i],
                                 2*hw[:, i].mean(), point[:, i].mean()-truth,
                                 point[:, i].var(ddof=1), var[:, i].mean(),
                                 np.sqrt(coverage[i]*(1-coverage[i])/repetitions), *np.sum(failures, axis=0)])
            file.flush()
            print(f"{task:14} {scenario:11} n={n:4} N={N:5} K={k:2} complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=400)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("gated_results.csv"))
    args = parser.parse_args()
    run(args.repetitions, args.output)
