"""Write the manuscript-ready LaTeX fragment from the final CSVs."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(newline='') as file:
        return list(csv.DictReader(file))


results = read_csv('results.csv')
routing = read_csv('routing.csv')
diagnostics = read_csv('expert_diagnostics.csv')
metadata = json.loads((HERE / 'metadata.json').read_text())
names = ['california_housing', 'bike_sharing']
methods = [row['method'] for row in results if row['dataset'] == names[0]]
lookup = {(row['dataset'], row['method']): row for row in results}
rows = []
for method in methods:
    cells = [method]
    for dataset, precision in zip(names, (4, 2)):
        r = lookup[dataset, method]
        cells += [f"{100*float(r['coverage']):.2f} ({100*float(r['coverage_mcse']):.2f})",
                  f"{float(r['mean_width']):.{precision}f} ({float(r['width_mcse']):.{precision}f})"]
    rows.append(' & '.join(cells) + r' \\')

region_names = [r'California: latitude $<36^\circ$N', r'California: latitude $\geq36^\circ$N',
                'Bike: non-working day', 'Bike: working day']
route_rows = []
for label, route, diag in zip(region_names, routing, diagnostics):
    assert (route['dataset'], route['region']) == (diag['dataset'], diag['region'])
    digits = 3 if route['dataset'] == names[0] else 1
    route_rows.append(' & '.join([label, f"{float(diag['expert1_rmse']):.{digits}f}",
                                  f"{float(diag['expert2_rmse']):.{digits}f}",
                                  f"{float(route['expert1_weight']):.3f} ({float(route['expert1_weight_mcse']):.3f})"])
                      + r' \\')


def reduction(dataset, comparison):
    return 100*(1-float(lookup[dataset, 'Gated MOE-PPI']['mean_width']) /
                float(lookup[dataset, comparison]['mean_width']))


full = [reduction(d, 'Full labelled') for d in names]
interaction = [reduction(d, 'Interaction projection') for d in names]
constant = [reduction(d, 'Constant simplex') for d in names]
reps = metadata['repetitions']
text = r"""\paragraph{Real-data mean inference.}
We study the California Housing outcome (in units of 100,000 US dollars) and hourly UCI Bike Sharing counts. A fixed random quarter of each dataset is reserved for auxiliary training, leaving empirical populations of sizes 15,480 and 13,035, respectively. Two gradient-boosted tree experts with the same architecture are trained on disjoint auxiliary regions, south versus north of $36^\circ$N for California and non-working versus working days for Bike Sharing. The routing feature is $T=(\mathrm{latitude}-36)/4$ or $T=2\,\mathrm{workingday}-1$, respectively, with an intercept. Both California experts use the eight standard covariates; the Bike experts use calendar, hour and weather covariates. All predictors are available without the outcome. Conditional on these fixed populations and experts, each of REPS repetitions independently samples $n=400$ labelled and $N=2{,}000$ unlabelled observations with replacement. The target is the empirical population mean. All semi-supervised methods share the same $20\%$ fitting and $80\%$ inference splits and optimize the two-sample variance criterion. The single expert is selected on the fitting split, its power and the simplex and gated powers lie in $[0,1]$, and the signed global and interaction projections use the pilot expert scores and, for the latter, their products with $T$. The fitted rules are frozen for held-out two-sample Wald inference. The full and split labelled-only baselines use 400 and 320 labels, respectively.

\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Real-data mean inference: empirical coverage (\%, nominal 95\%), mean interval width (outcome units), and Monte Carlo standard errors in parentheses. The lower panel reports regional expert RMSEs on the empirical population and the mean learned weight on expert 1 (expert 2 has the complementary weight).}
\label{tab:real-mean-gated}
\begin{tabular}{lrrrr}
\hline
& \multicolumn{2}{c}{California Housing} & \multicolumn{2}{c}{Bike Sharing} \\
Method & Coverage & Width & Coverage & Width \\
\hline
RESULT_ROWS
\hline
\end{tabular}

\smallskip
\begin{tabular}{lrrr}
\hline
Region & RMSE 1 & RMSE 2 & Mean weight 1 \\
\hline
ROUTE_ROWS
\hline
\end{tabular}
\end{table}

"""
text = text.replace('REPS', f'{reps:,}'.replace(',', r'{,}')).replace('RESULT_ROWS', '\n'.join(rows)).replace('ROUTE_ROWS', '\n'.join(route_rows))
text += (r"Table~\ref{tab:real-mean-gated} shows that the learned gate preferentially weights the expert trained in the corresponding region. "
         f"Its mean intervals are {full[0]:.1f}\\% and {full[1]:.1f}\\% shorter than full labelled-only intervals and "
         f"{constant[0]:.1f}\\% and {constant[1]:.1f}\\% shorter than constant simplex intervals in California and Bike Sharing, respectively. "
         f"The interaction projection captures most of the routing gain: the gate's additional width reductions are {interaction[0]:.1f}\\% and {interaction[1]:.1f}\\%, respectively. "
         "Coverage is close to the nominal level; the Bike Sharing interaction and gated methods both cover 94.7\\%, within one coverage MCSE of 95\\%. "
         "These results describe inference with deliberately region-trained experts on fixed empirical populations, and the Bike Sharing exercise targets an IID empirical distribution of hourly rows.\n")
(HERE / 'results.tex').write_text(text)
