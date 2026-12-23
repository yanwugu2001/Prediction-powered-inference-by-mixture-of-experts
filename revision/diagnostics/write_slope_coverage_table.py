"""Render the slope diagnostic table from its Monte Carlo summary."""

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def percentage(row):
    value = Decimal(row["covered"]) * 100 / Decimal(row["reps"])
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def main():
    with (ROOT / "slope_coverage_results.csv").open(newline="") as source:
        rows = {
            (r["run"], r["scenario"], int(r["n"]), r["se"]): r
            for r in csv.DictReader(source) if r["method"] == "Gated MOE-PPI"
        }
    designs = [
        ("Shared, original", "original", "shared", 400),
        ("Shared, independent", "independent", "shared", 200),
        ("", "independent", "shared", 400),
        ("", "independent", "shared", 800),
        ("", "independent", "shared", 1600),
        ("Homogeneous, independent", "independent", "homogeneous", 400),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Coverage diagnostics for the gated linear-slope interval at nominal $95\%$. "
        r"Both intervals use the same estimates and normal critical value. "
        r"The last column is the root mean squared sandwich standard error divided by the empirical standard deviation of the estimates.}",
        r"\label{tab:gated-slope-coverage}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Design & $n$ & Replications & \multicolumn{2}{c}{Coverage (\%)} & SE/SD \\",
        r"\cmidrule(lr){4-5}",
        r" & & & Sandwich & Conditional & \\",
        r"\midrule",
    ]
    for label, run, scenario, n in designs:
        estimated = rows[run, scenario, n, "sandwich"]
        exact = rows[run, scenario, n, "conditional_oracle"]
        assert estimated["reps"] == exact["reps"]
        lines.append(f"{label} & {n:,} & {int(estimated['reps']):,} & "
                     f"{percentage(estimated)} & {percentage(exact)} & "
                     f"{float(estimated['rms_se_over_sd']):.3f}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (ROOT / "gated-slope-coverage-table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
