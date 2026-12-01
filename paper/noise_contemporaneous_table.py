"""The contemporaneous Noise Test table (Section 3.2).

One column: the geometric mean of relMAE over the instance set, where 1 is the covariate-blind
floor. Rows follow `runs.TABLE_RUNS`, which orders the models by that score -- the paper's ranking
of cross-variate ability -- so the table reads as the ranking rather than needing one to be
inferred from it. TS-ICL's two configurations sit together, forecast before impute, although impute
scores slightly lower.

No cell is emphasised. The best row is best by two orders of magnitude and the table's point is the
spread across rows, not the winner.

Usage (from the repository root):
    python -m paper.noise_contemporaneous_table
"""

import pandas as pd

from utils import metrics
from experiments.noise_test import runs, score
from paper import latex, style

DECIMALS = 3
METRIC_HEAD = r"{relMAE $\downarrow$}"


def build(decimals=DECIMALS):
    scores, missing, _ = score.scores(rows=runs.TABLE_RUNS)
    if missing:
        raise SystemExit("not yet run: "
                         + ", ".join(f"{row.model}/{row.variant}" for row in missing))

    frame = pd.DataFrame({"relmae": {label: metrics.gmean(values)
                                     for label, values in scores.items()}})
    body = [f"{label} & {latex.cell(value, False, decimals)} " + r"\\"
            for label, value in frame["relmae"].items()]
    header = [rf"Model (config) & {METRIC_HEAD} \\"]
    spec = rf"l S[table-format=1.{decimals}]"
    return scores, frame, latex.tabular(spec, header, body)


def main():
    scores, frame, text = build()
    print(frame.round(DECIMALS).to_string())

    ranking = " > ".join(frame["relmae"].sort_values().index)
    print(f"\nranking: {ranking}")
    span = frame["relmae"].max() / frame["relmae"].min()
    print(f"spread across rows: {span:.0f}x, "
          f"{frame['relmae'].min():.3f} to {frame['relmae'].max():.3f}")
    style.write("noise_contemporaneous_table.tex", text)


if __name__ == "__main__":
    main()
