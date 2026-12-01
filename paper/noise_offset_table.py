"""The offset Noise Test table (Table 2, Section 3.3).

One column per offset. The horizon is the offset, so a column is not a harder version of the one
before it in the usual sense: it is a longer forecast of a relation reaching further back, and every
value it needs still lies in the context. That is what makes a row at the floor here conclusive --
the model is not being asked to infer anything, only to carry a value it has already seen across
the forecast boundary.

Emphasis marks the cells where a model measurably reads the covariate, not a per-column winner.
That is the one claim the table makes about an individual cell, and reading it off unaided means
comparing three decimals against a floor of 1 across forty cells. The threshold sits well clear of
every value on either side of it: the emphasised cells run to 0.885 and the plain ones start at
0.971, so no cell is near enough to the line for its rounding to decide the matter.

Usage (from the repository root):
    python -m paper.noise_offset_table
"""

import pandas as pd

from utils import metrics, protocol
from experiments.noise_test import offset, runs, score
from paper import latex, style

DECIMALS = 3
METRIC_HEAD = (rf"gmean relMAE over {protocol.OFFSET_INSTANCES} seeds "
               r"at offset $\delta$ $\downarrow$")

# Below this a row is doing something no covariate-blind predictor can. The covariate-blind floor
# is 1; the margin is what separates a reading from the noise around it.
READS_COVARIATE = 0.95


def build(decimals=DECIMALS):
    curves, missing, _ = score.sweep(runs.OFFSET_CASES, offset.DELTAS, rows=runs.OFFSET_RUNS)
    if missing:
        raise SystemExit("not yet run: " + ", ".join(f"{row.model}/{case}"
                                                     for row, case in missing))

    # a cell no run can fill -- see runs.OFFSET_UNSUPPORTED -- is left empty rather than dropped,
    # so the table shows that the configuration was asked and could not be
    frame = pd.DataFrame({delta: {row.label: metrics.gmean(curves[row.label][delta])
                                  if delta in curves.get(row.label, {}) else float("nan")
                                  for row in runs.OFFSET_RUNS}
                          for delta in offset.DELTAS})
    body = [f"{label} & "
            + " & ".join(latex.cell(value, value < READS_COVARIATE, decimals) for value in row)
            + r" \\"
            for label, row in frame.iterrows()]
    header = [rf"& \multicolumn{{{len(offset.DELTAS)}}}{{c}}{{{METRIC_HEAD}}} \\",
              rf"\cmidrule(lr){{2-{len(offset.DELTAS) + 1}}}",
              r"Model (config) & " + " & ".join(f"{{{d}}}" for d in offset.DELTAS) + r" \\"]
    spec = "l " + " ".join(f"S[table-format=1.{decimals}]" for _ in offset.DELTAS)
    return frame, latex.tabular(spec, header, body)


def main():
    frame, text = build()
    print(frame.round(DECIMALS).to_string())

    reading = frame.min(axis=1)
    for row in runs.OFFSET_RUNS:
        for delta in runs.OFFSET_UNSUPPORTED.get(row.key, ()):
            print(f"no cell at delta = {delta} for {row.label}: "
                  f"the model takes no future covariate that short")
    print("\nrows that read the covariate at some offset (the emphasised cells):")
    for label in reading[reading < READS_COVARIATE].index:
        useful = [d for d in offset.DELTAS if frame.loc[label, d] < READS_COVARIATE]
        print(f"  {label:40s} best {reading[label]:.3f}, below {READS_COVARIATE} at delta "
              f"{', '.join(str(d) for d in useful)}")
    for label in reading[reading >= READS_COVARIATE].index:
        print(f"  {label:40s} at the floor throughout (best {reading[label]:.3f})")

    marked = frame[frame < READS_COVARIATE].max().max()
    plain = frame[frame >= READS_COVARIATE].min().min()
    print(f"\nthe threshold is unambiguous: emphasised up to {marked:.3f}, "
          f"plain from {plain:.3f}")

    style.write("noise_offset_table.tex", text)


if __name__ == "__main__":
    main()
