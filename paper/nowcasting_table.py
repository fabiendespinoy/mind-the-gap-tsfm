"""The main nowcasting results table.

Rows are the reported runs grouped by model family, with the delimiter length in its own narrow
column so a model's name spans its two settings. Bold marks the best value in each column, decided
on the unrounded numbers.

Preamble this expects:
    \\usepackage{booktabs} \\usepackage{multirow} \\usepackage{etoolbox}
    \\usepackage{siunitx} \\usepackage{makecell}
    \\robustify\\bfseries
    \\sisetup{detect-weight=true, detect-family=true}

Usage (from the repository root):
    python -m paper.nowcasting_table
"""

import pandas as pd

from experiments.nowcasting import runs, table
from paper import latex, style

DECIMALS = 3
METRICS = ("relmae", "relwql")
METRIC_HEAD = {"relmae": "relMAE", "relwql": "relWQL"}

# The dagger sits on the model name rather than on the affected cells: trailing text inside an S
# column needs awkward escaping, and the caption names the columns anyway.
DAGGER = r"$^{\dagger}$"
DISPLAY = {
    ("moirai1", "large"): "Moirai-1 (large)" + DAGGER,
    # the qualifier goes on a second line so it does not widen the label column
    ("tabpfn", "zero-shot"): r"\makecell[l]{TabPFN-TS-3\\(w/o derived features)}",
}

# Rules separate model families, and the two Chronos-2 blocks, since continued pre-training is a
# different thing to compare against than a delimiter length.
BLOCKS = [
    (("chronos2", "zero-shot"),),
    (("chronos2", "cpt-targeted"), ("chronos2", "cpt-targeted-distill")),
    (("moirai1", "large"),),
    (("tsicl", "forecast"),),
    (("tsicl", "impute"),),
    (("tabpfn", "zero-shot"),),
    (("tirex2", "zero-shot"),),
]


def runs_of(model, variant):
    return [r for r in runs.TABLE_RUNS if r.model == model and r.variant == variant]


def body(frames, best, cases, decimals):
    """The table's rows, one block at a time, with a rule between blocks."""
    lines = []
    for position, block in enumerate(BLOCKS):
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
                         for case in cases for m in METRICS]
                lines.append(f"{label} & {run.delimiter} & " + " & ".join(cells) + r" \\")
        if position < len(BLOCKS) - 1:
            lines.append(r"\midrule")
    return lines


def build(cases=runs.CASES, decimals=DECIMALS):
    frames = {m: table.build(m) for m in METRICS}
    best = {m: latex.best_per_column(frames[m]) for m in METRICS}

    header = [
        " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{style.CASE_LABEL[c]}}}" for c in cases)
        + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 * i + 3}-{2 * i + 4}}}" for i in range(len(cases))),
        r" & {$L$} & "
        + " & ".join("{%s} & {%s}" % (METRIC_HEAD["relmae"], METRIC_HEAD["relwql"]) for _ in cases)
        + r" \\",
    ]
    spec = rf"l c *{{{2 * len(cases)}}}{{S[table-format=1.{decimals}]}}"
    return frames, latex.tabular(spec, header, body(frames, best, cases, decimals))


def main():
    frames, text = build()
    for metric in METRICS:
        for column, index in latex.ties(frames[metric], DECIMALS):
            print(f"note: {style.CASE_LABEL[column]}/{metric}: {index} prints the best value "
                  f"without being it")
    print(pd.concat({METRIC_HEAD[m]: frames[m] for m in METRICS}, axis=1).round(DECIMALS).to_string())
    print()
    style.write("nowcasting_table.tex", text)


if __name__ == "__main__":
    main()
