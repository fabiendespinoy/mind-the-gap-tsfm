"""The Revs-all robustness table.

Revs as reported, three recordings, beside the variant that lets all eighteen serve in turn as the
current recording. Both sides are scored at the single retrieval seed Revs-all was run at, so the
comparison is like for like -- which makes the left pair differ slightly from the main table, where
the Revs column is averaged over three seeds.

Moirai-1 is left out: it was not run on Revs-all, its lack of cross-variate skill being unambiguous
already.

Usage (from the repository root):
    python -m paper.revs_all_table
"""

import pandas as pd

from experiments.nowcasting import runs, table
from paper import latex, style
from paper.nowcasting_table import BLOCKS, DECIMALS, DISPLAY, METRIC_HEAD, METRICS, runs_of

SEEDS = (runs.DEFAULT_SEED,)
CASES = ("revs", "revs_all")
CASE_HEAD = {"revs": "Revs (3 recordings)", "revs_all": "Revs-all (18 recordings)"}

TABLE_BLOCKS = [tuple(p for p in block if p[0] != "moirai1") for block in BLOCKS]
TABLE_BLOCKS = [block for block in TABLE_BLOCKS if block]


def body(frames, best, decimals):
    lines = []
    for position, block in enumerate(TABLE_BLOCKS):
        for model, variant in block:
            group = runs_of(model, variant)
            name = DISPLAY.get((model, variant), group[0].label)
            for offset, run in enumerate(group):
                if offset:
                    label = ""
                elif len(group) > 1:
                    label = rf"\multirow{{{len(group)}}}{{*}}{{{name}}}"
                else:
                    label = name
                cells = [latex.cell(frames[m].loc[(run.label, run.delimiter), case],
                                    best[m][case] == (run.label, run.delimiter), decimals)
                         for case in CASES for m in METRICS]
                lines.append(f"{label} & {run.delimiter} & " + " & ".join(cells) + r" \\")
        if position < len(TABLE_BLOCKS) - 1:
            lines.append(r"\midrule")
    return lines


def build(decimals=DECIMALS):
    table_runs = [r for r in runs.TABLE_RUNS if r.model != "moirai1"]
    frames = {m: table.build(m, cases=CASES, table_runs=table_runs, seeds=SEEDS)
              for m in METRICS}
    best = {m: latex.best_per_column(frames[m]) for m in METRICS}

    header = [
        " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{CASE_HEAD[c]}}}" for c in CASES) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 * i + 3}-{2 * i + 4}}}" for i in range(len(CASES))),
        r" & {$L$} & "
        + " & ".join("{%s} & {%s}" % (METRIC_HEAD["relmae"], METRIC_HEAD["relwql"]) for _ in CASES)
        + r" \\",
    ]
    spec = rf"l c *{{{2 * len(CASES)}}}{{S[table-format=1.{decimals}]}}"
    return frames, latex.tabular(spec, header, body(frames, best, decimals))


def main():
    frames, text = build()
    shown = pd.concat({METRIC_HEAD[m]: frames[m] for m in METRICS}, axis=1)
    print(shown.round(DECIMALS).to_string())
    ratio = frames["relmae"]["revs_all"] / frames["relmae"]["revs"]
    print(f"\nRevs-all is harder by {100 * (ratio.min() - 1):.1f}% to "
          f"{100 * (ratio.max() - 1):.1f}% in relMAE\n")
    style.write("revs_all_table.tex", text)


if __name__ == "__main__":
    main()
