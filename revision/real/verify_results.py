"""Reconstruct population truth, replay draws, and independently verify CSV summaries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from run_real import HERE, DEFAULT_DATA, METHODS, load_population


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    meta = json.loads((HERE / 'metadata.json').read_text())
    data = pd.read_csv(HERE / 'replicates.csv')
    results = pd.read_csv(HERE / 'results.csv')
    routes = pd.read_csv(HERE / 'routing_replicates.csv')
    routing = pd.read_csv(HERE / 'routing.csv')
    diagnostics = pd.read_csv(HERE / 'expert_diagnostics.csv')
    reps, n, N = meta['repetitions'], meta['n'], meta['N']
    assert reps >= 4000 and n == 400 and N == 2000
    assert len(data) == 2*len(METHODS)*reps and len(results) == 2*len(METHODS)
    assert len(routes) == 4*reps and len(routing) == 4 and len(diagnostics) == 4
    assert not data.duplicated(['dataset', 'replicate', 'method']).any()
    assert not routes.duplicated(['dataset', 'replicate', 'region']).any()
    assert np.isfinite(data.select_dtypes('number')).all().all()
    assert (data.standard_error >= 0).all() and data.covered.isin([0, 1]).all()
    close(data.width, 2*norm.ppf(.975)*data.standard_error)
    for m in meta['datasets']:
        name = m['dataset']
        path = args.data_dir / m['source_file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == m['sha256']
        raw = pd.read_csv(path)
        target = raw['target' if name == 'california_housing' else 'cnt'].to_numpy()
        idx = np.random.default_rng(m['auxiliary_seed']).permutation(len(raw))
        aux, pop = idx[:len(raw)//4], idx[len(raw)//4:]
        assert len(aux) == m['auxiliary_rows'] and len(pop) == m['population_rows']
        assert not set(aux).intersection(pop)
        truth = target[pop].mean()
        close(truth, m['population_mean'])
        d = data[data.dataset == name]
        rr = results[results.dataset == name].set_index('method')
        assert set(rr.index) == set(METHODS)
        close(d.covered, (abs(d.estimate-truth) <= norm.ppf(.975)*d.standard_error).astype(int))
        base = d[d.method == METHODS[0]].sort_values('replicate')
        for method in METHODS:
            g = d[d.method == method].sort_values('replicate')
            assert np.array_equal(g.replicate, np.arange(1, reps+1))
            p, w = g.covered.mean(), g.width.mean()
            row = rr.loc[method]
            diff = g.width.to_numpy() - base.width.to_numpy()
            close([row.coverage, row.coverage_mcse, row.mean_width, row.width_mcse,
                   row.width_vs_full, row.width_difference_vs_full, row.paired_difference_mcse,
                   row.bias, row.empirical_sd, row.mean_estimated_variance],
                  [p, np.sqrt(p*(1-p)/reps), w, g.width.std(ddof=1)/np.sqrt(reps),
                   w/base.width.mean(), diff.mean(), diff.std(ddof=1)/np.sqrt(reps),
                   g.estimate.mean()-truth, g.estimate.std(ddof=1), np.mean(g.standard_error**2)])
        # Retrain each expert from its auxiliary sample, then independently replay
        # all iid draws and verify two labelled baselines and both signed projections.
        y, f, t, scale, _, diag = load_population(name, args.data_dir, m['auxiliary_seed'])
        close(y*scale, target[pop])
        for actual in diag:
            expected = diagnostics[(diagnostics.dataset == name) & (diagnostics.region == actual['region'])].iloc[0]
            for key in ('auxiliary_rows', 'population_rows', 'region_mean', 'expert1_rmse', 'expert2_rmse'):
                close(actual[key], expected[key])
        rng = np.random.default_rng(m['auxiliary_seed']+1)
        pivot = d.pivot(index='replicate', columns='method', values=['estimate', 'standard_error'])
        for r in range(1, reps+1):
            l, u = rng.integers(len(pop), size=n), rng.integers(len(pop), size=N)
            lf, lh, uf, uh = l[:n//5], l[n//5:], u[:N//5], u[N//5:]
            for method, rows in zip(METHODS[:2], (l, lh)):
                outcome = y[rows]*scale
                close([pivot.loc[r, ('estimate', method)], pivot.loc[r, ('standard_error', method)]],
                      [outcome.mean(), outcome.std(ddof=1)/np.sqrt(len(rows))])
            pilot = y[lf].mean()
            for method, interact in [(METHODS[4], False), (METHODS[5], True)]:
                def design(rows):
                    score = f[rows] - pilot
                    return np.c_[score, score*t[rows, None]] if interact else score
                x, z = design(lf), design(uf)
                # Weighted stacked least squares solves the two-sample projection
                # via SVD, independently of the runner's Gram-matrix pseudoinverse.
                X = np.vstack(((x-x.mean(0))/np.sqrt(len(lf)-1),
                               (z-z.mean(0))*np.sqrt((len(lh)/len(uh))/(len(uf)-1))))
                response = np.r_[(y[lf]-pilot)/np.sqrt(len(lf)-1), np.zeros(len(uf))]
                beta = np.linalg.lstsq(X, response, rcond=1e-4)[0]
                a, b = y[lh]-design(lh)@beta, design(uh)@beta
                close([pivot.loc[r, ('estimate', method)], pivot.loc[r, ('standard_error', method)]],
                      [(a.mean()+b.mean())*scale,
                       np.sqrt(a.var(ddof=1)/len(lh)+b.var(ddof=1)/len(uh))*scale])
        for region in m['regions']:
            g = routes[(routes.dataset == name) & (routes.region == region)]
            row = routing[(routing.dataset == name) & (routing.region == region)].iloc[0]
            assert len(g) == reps and g.expert1_weight.between(0, 1).all() and g.power.between(0, 1).all()
            close(g.expert1_weight + g.expert2_weight, np.ones(reps))
            close([row.expert1_weight, row.expert2_weight, row.expert1_weight_mcse, row.mean_power,
                   row.constant_fallbacks, row.all_starts_failed],
                  [g.expert1_weight.mean(), g.expert2_weight.mean(), g.expert1_weight.std()/np.sqrt(reps),
                   g.power.mean(), g.constant_fallback.sum(), g.all_starts_failed.sum()])
        print(f'{name}: validated hashes, split, expert RMSE, {reps} IID draw replays, baselines, projections, CIs and summaries')
    print(f'PASS: {len(data)} interval records; {len(routes)} regional routing records.')


if __name__ == '__main__':
    main()
