# Fixed-power and power-tuned MOE-PPI comparison

The synthetic comparison uses the same 12 designs, seeds and eight streams of 250 runs as the manuscript. Run python3 run.py --reps-per-stream 250 --workers 8 with NumPy. The resulting comparison.csv includes coverage, interval width, SE/SD, bias, power and paired width differences; design00.npz through design11.npz contain replication-level estimates and variances. Gated fixes power at one; Gated++ profiles the power. The global signed and labelled-only columns reproduce the existing baselines.

The real-data comparison uses the original trained-model specification and auxiliary/resampling seeds, with 4,000 resamples per empirical population. Run fixed_real.py with the directory ../../dataset/tabular/raw as its argument using the NumPy/SciPy/scikit-learn environment for the existing real-data study. fixed_real.csv records its replication-level results.
