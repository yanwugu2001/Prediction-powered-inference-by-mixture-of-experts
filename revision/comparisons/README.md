# Numerical comparisons

Run in this directory using Python 3 with NumPy and a C++17 compiler. The CSV files are included. Scripts overwrite their own results. Random streams depend on the worker partition in the original study.

1. The bundled full_sample_gated_results.csv contains the prior 2,000-repetition gate experiment. To regenerate, run python3 full_sample_gated_simulation.py --workers 8 --repetitions 2000.
2. Run python3 named.py for the paired comparison. This checks the labelled baseline against the bundled results in every design. Run python3 stability.py to cross-check the sharp linear design by direct SVD.
3. Run python3 gate_check.py for the independent 5,000-run checks. Task 0 denotes means and task 1 denotes the linear slope.
4. Run python3 affine.py for the variance experiment. The final two columns are paired standard errors against the gate for the linear and correctly specified interactions.
5. Build with c++ -std=c++17 -O3 -shared -fPIC sweep.cpp -o sweep.so. Run python3 qrun.py, python3 qcompare.py and python3 diagnostic.py. These are the initial quantile comparisons. See ../audit/ratios.py for the final ratios. The old unsmoothed_quantile_simulation.py file is included as a dependency for the labelled-only helper and constants only. Its original standalone experiment is superseded.
6. Run python3 tables.py to regenerate the TeX row files. Copy the seven row files into the manuscript experiments directory to rebuild the tables.

PPI++ follows arXiv 2311.01453 equation 8 with clipping. SADA follows arXiv 2509.21707 Section 3. MultiPPI uses the two-group fixed-allocation case of arXiv 2603.27414 Appendix C. These are independent implementations. The two CDF procedures apply scalar mean estimators to binary observations at each threshold. The interaction projections are additional diagnostics constructed for this paper.
