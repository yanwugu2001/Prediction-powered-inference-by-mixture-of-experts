"""Render the manuscript's tables from the Monte Carlo summary."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROWS = list(csv.DictReader((ROOT / "gated_results.csv").open()))
DATA = {(r["task"], r["scenario"], int(r["N"]), int(r["experts"]), r["method"]): r for r in ROWS}
assert len(ROWS) == len(DATA) == 180 and all(int(r["replications"]) == 600 for r in ROWS)


def cells(task, scenario, n_unlabelled, experts, methods):
    values = [DATA[task, scenario, n_unlabelled, experts, method] for method in methods]
    return " & ".join(f'{float(r["coverage"]):.3f} / {float(r["width"]):.3f}' for r in values)


def write_main():
    methods = ("Labelled only (full)", "Constant simplex", "Interaction projection", "Gated MOE-PPI")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Complementary-expert simulations. Each entry gives empirical coverage and average interval width at nominal $95\%$ coverage. The Monte Carlo standard error of coverage is approximately $0.009$ near $0.95$.}",
        r"\label{tab:gated-main}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Target & Regime & Labelled only & Constant & Interaction & Gated \\",
        r" & & (full) & simplex & projection & MOE-PPI \\",
        r"\midrule",
    ]
    for task, title, n_unlabelled, scenarios in [
        ("mean", "Mean", 2000, ("smooth", "sharp", "homogeneous")),
        ("linear slope", "Linear slope", 2000, ("smooth", "sharp", "homogeneous")),
        ("logistic slope", "Logistic slope", 4000, ("smooth", "homogeneous")),
    ]:
        for i, scenario in enumerate(scenarios):
            heading = title if i == 0 else ""
            lines.append(f"{heading} & {scenario.capitalize()} & "
                         + cells(task, scenario, n_unlabelled, 2, methods) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (ROOT / "gated-main-table.tex").write_text("\n".join(lines) + "\n")


def write_sensitivity():
    methods = ("Labelled only (full)", "Constant simplex", "Interaction projection",
               "Gated rectifier-only", "Gated MOE-PPI")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Sensitivity to the number of experts and the sample ratio in the smooth-switch mean experiment. Entries give empirical coverage and average interval width.}",
        r"\label{tab:gated-sensitivity}",
        r"\begin{tabular}{rrccccc}",
        r"\toprule",
        r"$N/n$ & $K$ & Labelled only & Constant & Interaction & Gated & Gated \\",
        r" & & (full) & simplex & projection & (rectifier) & (full variance) \\",
        r"\midrule",
    ]
    for ratio in (1, 5, 20):
        for experts in (2, 5, 10):
            lines.append(f"{ratio} & {experts} & "
                         + cells("mean", "smooth", 400 * ratio, experts, methods) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (ROOT / "gated-sensitivity-table.tex").write_text("\n".join(lines) + "\n")


def write_shared():
    methods = ("Labelled only (full)", "Single expert PPI++", "Constant simplex",
               "Signed global projection", "Polynomial interaction projection", "Gated MOE-PPI")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Comparisons when the experts share a useful signal and have region-specific advantages. Each entry gives empirical coverage and mean interval width. All methods have the same total label budget.}",
        r"\label{tab:gated-shared}",
        r"\begin{tabular}{lrcccccc}",
        r"\toprule",
        r"Target & $N/n$ & Label-only & Single & Constant & Global & Cubic & Gated \\",
        r" & & (full) & PPI++ & simplex & projection & projection & MOE-PPI \\",
        r"\midrule",
    ]
    for task, title, ratios in [("mean", "Mean", (1, 5, 20)), ("linear slope", "Linear slope", (5,))]:
        for i, ratio in enumerate(ratios):
            heading = title if i == 0 else ""
            lines.append(f"{heading} & {ratio} & "
                         + cells(task, "shared", 400 * ratio, 2, methods) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (ROOT / "gated-shared-table.tex").write_text("\n".join(lines) + "\n")


def write_ratio():
    methods = ("Labelled only (full)", "Constant simplex", "Gated rectifier-only", "Gated MOE-PPI")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Effect of the fitting criterion in the smooth-switch mean experiment with two experts. Each entry gives empirical coverage and average interval width. Both gated methods use two-sample standard errors.}",
        r"\label{tab:gated-ratio}",
        r"\begin{tabular}{rcccc}",
        r"\toprule",
        r"$N/n$ & Labelled only (full) & Constant simplex & Gated (rectifier) & Gated (full variance) \\",
        r"\midrule",
    ]
    for ratio in (1, 5, 20):
        lines.append(f"{ratio} & " + cells("mean", "smooth", 400 * ratio, 2, methods) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (ROOT / "gated-ratio-table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write_main()
    write_sensitivity()
    write_shared()
    write_ratio()
