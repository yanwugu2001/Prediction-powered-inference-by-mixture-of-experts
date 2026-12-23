# MOE-PPI revision experiments

Run each script from its own directory. Results are included so that numerical summaries can be checked without rerunning all simulations. Regeneration overwrites local results. Use Python 3.13 with NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3 and scikit-learn 1.6.1 for the real-data and target studies. The quantile sweep requires a C++17 compiler.

| Directory | Study |
|---|---|
| [power](power/) | Fixed and fitted power, including the full-sample constant and gated estimators |
| [comparisons](comparisons/) | Baselines, projection diagnostics and quantile test inversion |
| [checks](checks/) | Binary regression, median risk gaps and design checks |
| [targets](targets/) | Target-specific regression and multiple roots |
| [real](real/) | Regional experts using the two CSV files under dataset/tabular/raw |
| [diagnostics](diagnostics/) | Earlier simulations and coverage diagnostics |

Use the power study for fixed versus fitted power and [audit](audit/) for the final SADA checks and the paired median comparisons at N/n = 5, 10, 20, 50. The comparisons directory includes earlier baseline runs at 1, 5 and 20. Run ratios.py in audit after compiling sweep.cpp. The standalone table scripts reproduce their component studies. They do not assemble the final combined manuscript tables.

## Verify saved results

From the repository root, with the dependencies above installed, run

```sh
python3 revision/targets/verify_results.py
python3 revision/real/verify_results.py --data-dir dataset/tabular/raw
```

See each study directory for simulation settings and random seeds.
