"""Fixed-design real-data mean inference; run from any working directory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / 'data'
METHODS = ('Full labelled', 'Split labelled', 'Single expert PPI++', 'Constant simplex',
           'Signed global projection', 'Interaction projection', 'Gated MOE-PPI')
N, U = 400, 2000
NF, UF = N // 5, U // 5
RHO = (N - NF) / (U - UF)
Z = norm.ppf(.975)


def centered(a):
    return a - a.mean(axis=0)


def load_population(name, root, seed):
    path = root / f'{name}.csv'
    raw = pd.read_csv(path)
    if name == 'california_housing':
        features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population',
                    'AveOccup', 'Latitude', 'Longitude']
        x = raw[features].to_numpy(float)
        y = raw.target.to_numpy(float)
        t = (raw.Latitude.to_numpy() - 36) / 4
        regions = ('Latitude < 36 N', 'Latitude >= 36 N')
        units = '100,000 USD'
        scale = 1.
    else:
        features = ['season', 'yr', 'mnth', 'hr', 'weathersit', 'temp', 'atemp',
                    'hum', 'windspeed']
        x = raw[features].to_numpy(float)
        y = raw.cnt.to_numpy(float)
        t = 2 * raw.workingday.to_numpy(float) - 1
        regions = ('Non-working day', 'Working day')
        units = 'rentals per hour'
        scale = 100.
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(t).all()
    perm = np.random.default_rng(seed).permutation(len(y))
    aux, pop = perm[:len(y)//4], perm[len(y)//4:]
    assert len(np.intersect1d(aux, pop)) == 0 and len(aux) + len(pop) == len(y)
    group = t >= 0
    f = np.empty((len(pop), 2))
    aux_counts = []
    for k in range(2):
        train = aux[group[aux] == k]
        aux_counts.append(len(train))
        model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                                               learning_rate=.08, min_samples_leaf=20,
                                               l2_regularization=1., early_stopping=False,
                                               random_state=seed)
        model.fit(x[train], y[train] / scale)
        f[:, k] = model.predict(x[pop])
    y_pop = y[pop] / scale
    diagnostics = []
    for k, region in enumerate(regions):
        mask = group[pop] == k
        errors = (f[mask] - y_pop[mask, None]) * scale
        diagnostics.append(dict(dataset=name, region=region, auxiliary_rows=aux_counts[k],
                                population_rows=int(mask.sum()), region_mean=float(y[pop][mask].mean()),
                                expert1_rmse=float(np.sqrt(np.mean(errors[:, 0]**2))),
                                expert2_rmse=float(np.sqrt(np.mean(errors[:, 1]**2)))))
    metadata = dict(dataset=name, source_file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    rows=len(y), auxiliary_rows=len(aux), population_rows=len(pop),
                    population_mean=float(y[pop].mean()), units=units, numerical_scale=scale,
                    predictors=features, auxiliary_seed=seed, regions=regions)
    # Region diagnostics and population truth are used for reporting only.
    return y_pop, f, t[pop], scale, metadata, diagnostics


def fit_rules(y, fl, fu, tl, tu):
    """Fit on labelled/unlabelled first fifths only; return frozen augmentation rules."""
    s = centered(y)
    pilot = y.mean()
    dl, du = centered(fl), centered(fu)
    gram = dl.T @ dl / (NF-1) + RHO * du.T @ du / (UF-1)
    cross = dl.T @ s / (NF-1)

    def objective(beta):
        return float(beta @ gram @ beta - 2 * cross @ beta)

    # Nonnegative coefficients with sum <= 1 encode power times simplex weights.
    vertices = np.eye(2)
    singles = [np.clip(cross[k] / gram[k, k], 0, 1) * vertices[k]
               if gram[k, k] > 0 else np.zeros(2) for k in range(2)]
    single = min(singles, key=objective)
    signed = np.linalg.pinv(gram, rcond=1e-8) @ cross
    # Exact convex quadratic solution: interior, two axes, or sum=1 edge.
    candidates = [np.zeros(2), *singles]
    if np.all(signed >= 0) and signed.sum() <= 1:
        candidates.append(signed)
    d = vertices[0] - vertices[1]
    denom = d @ gram @ d
    w = np.clip((d @ (cross - gram @ vertices[1])) / denom, 0, 1) if denom > 0 else .5
    candidates.append(np.array([w, 1-w]))
    constant = min(candidates, key=objective)
    assert objective(constant) <= objective(single) + 1e-9

    def dictionary(f, t):
        scores = f - pilot
        return np.column_stack((scores, scores * t[:, None]))

    il, iu = centered(dictionary(fl, tl)), centered(dictionary(fu, tu))
    interaction = np.linalg.pinv(il.T @ il / (NF-1) + RHO * iu.T @ iu / (UF-1),
                                 rcond=1e-8) @ (il.T @ s / (NF-1))

    xl, xu = np.column_stack((np.ones(NF), tl)), np.column_stack((np.ones(UF), tu))
    difference_l, difference_u = fl[:, 0] - fl[:, 1], fu[:, 0] - fu[:, 1]

    def profile(a, gradient=False):
        wl, wu = expit(xl @ a), expit(xu @ a)
        hl = centered(fl[:, 1] + wl * difference_l)
        hu = centered(fu[:, 1] + wu * difference_u)
        covariance = s @ hl / (NF-1)
        curvature = hl @ hl / (NF-1) + RHO * (hu @ hu) / (UF-1)
        power = np.clip(covariance / curvature, 0, 1) if curvature > 0 else 0.
        value = power**2 * curvature - 2*power*covariance
        if not gradient:
            return value, power
        gl = (wl * (1-wl) * difference_l)[:, None] * xl
        gu = (wu * (1-wu) * difference_u)[:, None] * xu
        grad = 2*power*((power*hl-s) @ gl)/(NF-1) + 2*RHO*power**2*(hu @ gu)/(UF-1)
        return value, grad

    # Include the fitted constant in the softmax closure, as in the simulation.
    power = constant.sum()
    weight = constant[0]/power if power > 0 else .5
    a_const = np.log(np.clip(weight, 1e-5, 1-1e-5) / np.clip(1-weight, 1e-5, 1-1e-5))
    starts = [np.array([0., 0.]), np.array([0., 3.]), np.array([0., -3.]),
              np.array([np.clip(a_const, -8, 8), 0.])]
    best, params, gate_power = objective(constant), None, power
    converged = False
    for start in starts:
        res = minimize(lambda a: profile(a, True), start, jac=True, method='L-BFGS-B',
                       bounds=[(-8, 8), (-8, 8)], options={'maxiter': 90, 'ftol': 1e-10})
        converged |= bool(res.success)
        for a in (start, res.x):
            if np.isfinite(a).all():
                value, p = profile(a)
                if value < best - 1e-12:
                    best, params, gate_power = value, a.copy(), p
    assert best <= objective(constant) + 1e-9

    def gate_weights(t):
        return np.full(len(t), weight) if params is None else expit(params[0] + params[1]*t)

    def gated(f, t):
        w = gate_weights(t)
        return gate_power * (w*f[:, 0] + (1-w)*f[:, 1])

    rules = [lambda f, t: f @ single, lambda f, t: f @ constant,
             lambda f, t: f @ signed, lambda f, t: dictionary(f, t) @ interaction, gated]
    return rules, gate_weights, gate_power, params is None, not converged


def ci(y, hl=None, hu=None):
    if hl is None:
        return y.mean(), y.var(ddof=1)/len(y)
    rectifier = y - hl
    return rectifier.mean() + hu.mean(), rectifier.var(ddof=1)/len(y) + hu.var(ddof=1)/len(hu)


def run_dataset(name, root, seed, repetitions):
    y, f, t, scale, meta, diagnostic = load_population(name, root, seed)
    rng = np.random.default_rng(seed+1)
    records, routes = [], []
    for r in range(repetitions):
        # Two independent IID samples, with replacement; overlap is permitted.
        l, u = rng.integers(len(y), size=N), rng.integers(len(y), size=U)
        lf, lh, uf, uh = l[:NF], l[NF:], u[:UF], u[UF:]
        rules, weights, power, fallback, failed = fit_rules(y[lf], f[lf], f[uf], t[lf], t[uf])
        estimates = [ci(y[l]), ci(y[lh])]
        estimates.extend(ci(y[lh], rule(f[lh], t[lh]), rule(f[uh], t[uh])) for rule in rules)
        for method, (estimate, var) in zip(METHODS, estimates):
            assert np.isfinite(estimate) and np.isfinite(var) and var >= 0
            estimate *= scale
            se = np.sqrt(var) * scale
            width = 2*Z*se
            covered = abs(estimate-meta['population_mean']) <= Z*se
            records.append(dict(dataset=name, replicate=r+1, method=method, estimate=estimate,
                                standard_error=se, width=width, covered=int(covered)))
        w = weights(t[uh])
        for k, region in enumerate(meta['regions']):
            mask = (t[uh] >= 0) == k
            assert mask.any()
            routes.append(dict(dataset=name, replicate=r+1, region=region,
                               expert1_weight=w[mask].mean(), expert2_weight=1-w[mask].mean(),
                               power=power, constant_fallback=int(fallback), all_starts_failed=int(failed)))
        if (r+1) % 100 == 0:
            print(f'{name}: {r+1}/{repetitions}', flush=True)
    return records, routes, meta, diagnostic


def summarize(records, routes, metadata):
    results = []
    for (dataset, method), g in records.groupby(['dataset', 'method'], sort=False):
        truth = next(m['population_mean'] for m in metadata if m['dataset'] == dataset)
        coverage, width = g.covered.mean(), g.width.mean()
        baseline = records[(records.dataset == dataset) & (records.method == METHODS[0])].width.to_numpy()
        diff = g.width.to_numpy() - baseline
        results.append(dict(dataset=dataset, method=method, n=N, N=U, n_fit=NF, N_fit=UF,
                            repetitions=len(g), truth=truth, coverage=coverage,
                            coverage_mcse=np.sqrt(coverage*(1-coverage)/len(g)), mean_width=width,
                            width_mcse=g.width.std()/np.sqrt(len(g)), width_vs_full=width/baseline.mean(),
                            width_difference_vs_full=diff.mean(), paired_difference_mcse=diff.std(ddof=1)/np.sqrt(len(g)),
                            bias=g.estimate.mean()-truth, empirical_sd=g.estimate.std(),
                            mean_estimated_variance=np.mean(g.standard_error**2)))
    route_summary = []
    for (dataset, region), g in routes.groupby(['dataset', 'region'], sort=False):
        route_summary.append(dict(dataset=dataset, region=region, repetitions=len(g),
                                  expert1_weight=g.expert1_weight.mean(), expert2_weight=g.expert2_weight.mean(),
                                  expert1_weight_mcse=g.expert1_weight.std()/np.sqrt(len(g)),
                                  mean_power=g.power.mean(), constant_fallbacks=g.constant_fallback.sum(),
                                  all_starts_failed=g.all_starts_failed.sum()))
    return pd.DataFrame(results), pd.DataFrame(route_summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--repetitions', type=int, default=4000)
    args = parser.parse_args()
    all_records, all_routes, metadata, diagnostics = [], [], [], []
    for name, seed in [('california_housing', 202612151), ('bike_sharing', 202612152)]:
        records, routes, meta, diag = run_dataset(name, args.data_dir, seed, args.repetitions)
        all_records.extend(records)
        all_routes.extend(routes)
        metadata.append(meta)
        diagnostics.extend(diag)
    records, routes = pd.DataFrame(all_records), pd.DataFrame(all_routes)
    results, route_summary = summarize(records, routes, metadata)
    for filename, frame in [('replicates.csv', records), ('routing_replicates.csv', routes),
                            ('results.csv', results), ('routing.csv', route_summary),
                            ('expert_diagnostics.csv', pd.DataFrame(diagnostics))]:
        frame.to_csv(HERE / filename, index=False)
    (HERE / 'metadata.json').write_text(json.dumps(dict(datasets=metadata, n=N, N=U,
        repetitions=args.repetitions, versions=dict(numpy=np.__version__, scipy=scipy.__version__,
        pandas=pd.__version__, sklearn=sklearn.__version__)), indent=2)+'\n')
    print(results[['dataset', 'method', 'coverage', 'coverage_mcse', 'mean_width', 'width_mcse']].to_string(index=False))
    print(route_summary.to_string(index=False))


if __name__ == '__main__':
    main()
