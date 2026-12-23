# Real-data mean inference with regional experts

## Reproduce the run

The final run uses 4,000 Monte Carlo replications **per dataset**, with NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3 and scikit-learn 1.6.1. Both data files were available locally. The input files are in ../../dataset/tabular/raw/. `metadata.json` records SHA-256 hashes, the source filenames, auxiliary split seeds, population sizes and actual population means. Obtain the same CSV files and pass their containing directory explicitly (absolute or relative to the working directory). California Housing uses the standard 20,640-row eight-feature dataset with `target` in $100,000 units. Bike Sharing uses the 17,379 hourly observations from the UCI Bike Sharing dataset, with outcome `cnt` (rentals per hour). The local copy has already removed the component count fields and row identifier. The runner expects the named columns in the two source CSVs.

Run in this directory:

```sh
DATA_DIR='../../dataset/tabular/raw'
# On another machine, e.g. DATA_DIR='../../dataset/tabular/raw'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 run_real.py --data-dir "$DATA_DIR" --repetitions 4000 > run.log 2>&1
python3 make_table.py
python3 verify_results.py --data-dir "$DATA_DIR" > verify.log 2>&1
```

`--data-dir` should point to the directory above; `--repetitions` defaults to 4000. A different Python with the listed dependencies also works. Outputs are always written beside the scripts. Verification is designed for the final design (at least 4,000 repetitions). The two raw CSV files need not be placed in the experiment directory. The outcome means are approximately 2.06772 and 190.27043, respectively, in original units.

## Fixed design and leakage prevention

- Use a single random permutation of each data file (seeds 202612151 for California and 202612152 for Bike Sharing). The first floor(0.25 × row count) rows form the independent, disjoint auxiliary training set (5,160 and 4,344 labels). Its complement is the empirical population (15,480 and 13,035 rows). Expert training and population construction are fixed across the Monte Carlo draws. The auxiliary training budget is common to every semi-supervised method, and distinct from the repeated inference label budget.
- The two experts are regional histogram gradient-boosted regressors with 100 boosting iterations, 15 leaves, learning rate 0.08, minimum leaf size 20, L2 regularization 1 and no early stopping. The regional split and routing features are specified in code before fitting or evaluating. California expert 1 trains on auxiliary latitude <36°N and expert 2 on latitude ≥36°N. Both use the eight standard covariates (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`); routing is `T=(Latitude-36)/4`. Bike expert 1 trains on non-working days and expert 2 on working days; both use `season`, `yr`, `mnth`, `hr`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`; routing is `T=2*workingday-1`. All predictor inputs are available without the response. The Bike outcome is divided by 100 internally for numerical stability; reported estimates, RMSEs and widths are back-transformed.
- Each replication draws n=400 labelled indices and N=2,000 unlabelled indices independently and uniformly with replacement from the remaining population, using seed 202612152 for California and 202612153 for Bike (separate random generator instances). Repeated rows and coincident labelled/unlabelled indices are allowed by the IID empirical distribution. Only the labelled sample exposes its outcomes. The first 80 labelled and 400 unlabelled observations fit every augmentation rule; the remaining 320 labelled and 1,600 unlabelled observations are used for inference. All methods see identical samples and splits. The empirical population outcome mean and full-population regional RMSEs are reporting quantities only, never training or tuning inputs.
- No validation against the original full population is used to select hyperparameters, routing bases, experts, or fitted rules. The regional models deliberately encode a natural specialization design, so the conclusions describe these candidates. The IID empirical-population target is conditional on this fixed auxiliary split, and for Bike Sharing does not represent a prospective chronological forecast or time-series confidence interval.

## Estimator and methods

Let m=320 and M=1,600, rho=m/M=0.2. Fit an augmentation h(X) by minimizing the fitting-split estimate of `Var(Y-h) + rho Var(h)` using separately centered labelled and unlabelled evaluations and sample variances (ddof=1). All powers are fitted on this split and constrained to [0,1]. With frozen h, the held-out estimate is `mean(Y_l-h_l)+mean(h_u)`, with estimated variance `var(Y_l-h_l)/m+var(h_u)/M`. Report normal 95% Wald intervals, using 1.95996 times the estimated standard error. The labelled-only methods use the ordinary sample mean and sample variance divided by their sample size.

1. Full labelled baseline: all 400 labels; split baseline: the same 320 held-out labels as the semi-supervised methods.
2. Single expert PPI++: independently profile the power for each expert, then select the fitting-variance-minimizing expert.
3. Constant simplex: minimize the exact quadratic on two nonnegative expert coefficients with sum at most one (sum = power). The candidate faces and interior are checked explicitly.
4. Signed global projection: use centered mean-score dictionary `(f1-pilot, f2-pilot)`, where the pilot is the fitting labelled sample mean. Subtracting the pilot leaves the constant projection equivalent to a signed linear combination of the predictions for mean inference. Coefficients are unrestricted.
5. Interaction projection: append both pilot expert scores multiplied by T. Use the same two-sample normal equations as for the global projection and pseudoinverse tolerance 1e-8 on the Gram matrix.
6. Gated MOE-PPI: h(X) = power × [w(T) f1 + (1-w(T)) f2], with w(T)=logistic(a+bT). Profile the power analytically, optimize the resulting variance objective with analytic gradients and L-BFGS-B bounded to [-8,8] for both coefficients, and evaluate four pre-specified starts (zero, slopes ±3, and the constant-fit logit). Include the constant fit as a candidate in the softmax closure, matching the reference simulation's fallback. No held-out quantity enters selection. The regional weights are raw softmax weights (before power), averaged over held-out unlabelled observations within region and then over replications; expert 2 is the complement. The regional MCSE is based on the variation of these per-replication means. Powers and optimizer diagnostics are also recorded.

## Outputs and verification

- `results.csv`: empirical coverage, coverage MCSE, average original-unit interval width, width MCSE, width ratio and paired width difference to full labelled-only including its MCSE, bias, empirical SD and average estimated variance. Coverage MCSE is sqrt(p(1-p)/R); width MCSE is the replicate width SD / sqrt(R).
- `replicates.csv`: all 56,000 individual interval records, including estimates and standard errors.
- `routing.csv`, `routing_replicates.csv`: four regional summaries and all 16,000 region-by-replication routing records, including power and optimization diagnostics.
- `expert_diagnostics.csv`: fixed-population region counts and RMSEs in original units for the two auxiliary-trained experts. These demonstrate the designed specialization without using those results in fitting.
- `metadata.json`, `run.log`, `verify.log`: data hashes, configuration, execution and verification reports.
- `results.tex`: standalone manuscript fragment, generated by `make_table.py`; no preamble or color macros. Both coverage and widths show MCSEs. The lower table panel shows learned regional routing.
- `verify_results.py`: independently validates source hashes, disjoint split and truth, refits the auxiliary predictors, replays all labelled and unlabelled IID draws, reconstructs full and split labelled estimates and both projections via weighted stacked least squares, checks interval widths and coverage flags, and recomputes each summary and regional routing statistic from the replicate records.

The intended comparison is conditional on the empirical populations and the chosen auxiliary models. In particular, the flexible interaction benchmark shares the same routing feature and often captures much of the gate's gain; interval coverage should be considered alongside width.

Run `python paired_widths.py` to regenerate paired_widths.csv with paired width differences and delta-method MCSEs for percentage reductions.
