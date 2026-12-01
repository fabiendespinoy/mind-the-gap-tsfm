"""The lagged Noise Test tables: the full one (Table 5, in the appendix) and a short one.

One column per bound on the lag, starting at zero, which is the contemporaneous test itself: the
first column is not a comparable run but the same run, so a table reads as what a lag costs each
model relative to its own contemporaneous score rather than relative to another model's.

The full table prints every reported configuration, five of the seven of which sit at the
covariate-blind floor from the first lag on. The short one prints only the configurations a lag
changes; it was the main-text table of earlier drafts and is no longer used in the manuscript. Both
come from one sweep, so the shared rows are the same numbers and not two computations of them.

No cell is emphasised. The comparison is along a row -- whether a model's cross-variate skill
survives the relation moving back in time -- and marking a per-column winner would read it as a
ranking, which the contemporaneous table already gives.

The caption reports the lags actually drawn, which are printed here. The axis is the bound on a
uniform draw, so it overstates the distance: at a bound of 64 the mean lag is about 34.

Usage (from the repository root):
    python -m paper.noise_lag_table
"""

import pandas as pd

from utils import metrics
from experiments.noise_test import lag, runs, score
from paper import latex, style

DECIMALS = 3
METRIC_HEAD = r"gmean relMAE at max lag $\delta_{\max}$ $\downarrow$"

# which rows each emitted table prints, and what it is written to
TABLES = (("noise_lag_table.tex", "main text", runs.LAG_TABLE_RUNS),
          ("noise_lag_table_full.tex", "appendix", runs.LAG_RUNS))


def frame_of(curves, rows, decimals=DECIMALS):
    """The table for one set of rows, in the order `rows` lists them."""
    return pd.DataFrame({max_lag: {row.label: metrics.gmean(curves[row.label][max_lag])
                                   for row in rows}
                         for max_lag in lag.MAX_LAGS})


def tabular(frame, decimals=DECIMALS):
    body = [f"{label} & " + " & ".join(latex.cell(value, False, decimals) for value in row)
            + r" \\"
            for label, row in frame.iterrows()]
    header = [rf"& \multicolumn{{{len(lag.MAX_LAGS)}}}{{c}}{{{METRIC_HEAD}}} \\",
              rf"\cmidrule(lr){{2-{len(lag.MAX_LAGS) + 1}}}",
              r"Model (config) & " + " & ".join(f"{{{d}}}" for d in lag.MAX_LAGS) + r" \\"]
    spec = "l " + " ".join(f"S[table-format=1.{decimals}]" for _ in lag.MAX_LAGS)
    return latex.tabular(spec, header, body)


def build():
    """Both tables, from one sweep over the stored runs."""
    curves, missing, _ = score.sweep(runs.LAG_CASES, lag.MAX_LAGS, rows=runs.LAG_RUNS)
    if missing:
        raise SystemExit("not yet run: " + ", ".join(f"{row.model}/{case}"
                                                     for row, case in missing))
    return [(name, what, frame_of(curves, rows)) for name, what, rows in TABLES]


def main():
    tables = build()
    for name, what, frame in tables:
        print(f"\n{what}  ({len(frame)} rows)")
        print(frame.round(DECIMALS).to_string())

    realized = [lag.realized_lags(runs.build_instances(case)) for case in runs.LAG_CASES]
    print("\nlags actually drawn, per column (uniform in 1 .. delta):")
    print("  delta     " + "  ".join(f"{d:>6d}" for d in lag.MAX_LAGS))
    print("  mean      " + "  ".join(f"{mean:6.1f}" for mean, _ in realized))
    print("  largest   " + "  ".join(f"{most:6d}" for _, most in realized))

    full = tables[-1][2]
    first, last = full.columns[0], full.columns[-1]
    print(f"\nwhat the lag costs, delta = {first} -> {last}:")
    for label, row in full.iterrows():
        print(f"  {label:40s} {row[first]:.3f} -> {row[last]:.3f}  "
              f"({abs(row[last] - 1.0):.3f} from the covariate-blind floor)")

    print()
    for name, _, frame in tables:
        style.write(name, tabular(frame))


if __name__ == "__main__":
    main()
