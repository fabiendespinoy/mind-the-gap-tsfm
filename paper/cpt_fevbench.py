"""What continued pretraining costs on ordinary forecasting (Section 5, and its appendix).

Each variant is compared with the released weights one task at a time, over fev-bench's 100 tasks:
a point is one task, the released model's error on the x-axis and the continued-pretrained model's
on the y. A point on the diagonal is a task the recipe left alone, and the dotted lines are the
+-10% band. Read across the four panels, the figure says which ingredient is responsible for the
damage: the targeted freeze barely moves the points, and training every parameter drags them well
above the diagonal whether or not distillation is there to hold them back.

Two figures from one set of numbers. The main text shows WQL with cross learning off, one panel per
variant on one shared axis range, so the spread of the worst variant is directly comparable with
the others. The appendix shows both headline metrics against both cross-learning settings, since a
recipe that preserved one and not the other would be a different claim.

The annotation is what the panels are read for: the change in geometric-mean error against the
released weights, and how many of the 100 tasks stay inside the band. Both are computed from the
points drawn, so neither can disagree with the panel it labels.

Which ingredient each run carries was read off its checkpoint for `cpt-targeted` and
`cpt-targeted-distill`, whose weights are in `checkpoints/` (untracked) and show only the
group-attention tensors changed. For the other two it rests on the name the run was trained under,
their checkpoints not being here -- so the second and fourth panels, (b) and "neither", are labelled
from provenance rather than from evidence.

Usage (from the repository root):
    python -m paper.cpt_fevbench
"""

import numpy as np
import pandas as pd

from data.fevbench import read as fevbench
from utils.metrics import gmean
from paper import style

RELEASED = "zero-shot"

# The four runs, in the order the manuscript reads them: one ingredient, the other, both, neither.
VARIANTS = ("cpt-targeted", "cpt-full-distill", "cpt-targeted-distill", "cpt-full")
TITLE = {"cpt-targeted": "(a) targeted training",
         "cpt-full-distill": "(b) distillation",
         "cpt-targeted-distill": "(a) + (b)",
         "cpt-full": "neither"}

SETTINGS = ("nocross", "cross")
SETTING_LABEL = {"cross": "cross learning on", "nocross": "cross learning off"}
METRICS = ("WQL", "MASE")

MAIN_METRIC, MAIN_SETTING = "WQL", "nocross"
BAND = 1.10                     # the dotted band: a task within +-10% of the released weights
MAIN_SIZE = (style.TEXT_WIDTH, 1.95)
FULL_SIZE = (style.TEXT_WIDTH, 7.0)
COLOR = style.MODEL_COLOR["chronos2"]


def errors(metric, setting):
    """The task-by-run error matrix: the released weights first, then the four variants."""
    names = [fevbench.name(variant, setting) for variant in (RELEASED,) + VARIANTS]
    frame = fevbench.table(names, metric)
    frame.columns = (RELEASED,) + VARIANTS
    return frame


def statistics(frame, variant):
    """How one panel differs from the diagonal: the gmean change, and the tasks inside the band."""
    released, trained = frame[RELEASED].to_numpy(), frame[variant].to_numpy()
    ratio = trained / released
    return {"change": gmean(trained) / gmean(released) - 1.0,
            "within": int(((ratio <= BAND) & (ratio >= 1 / BAND)).sum()),
            "worse": int((ratio > 1).sum()),
            "tasks": len(ratio)}


def limits(metric, settings):
    """One log range per metric, shared by every panel showing it, so panels compare directly."""
    values = np.concatenate([errors(metric, setting).to_numpy().ravel() for setting in settings])
    return 0.8 * values.min(), 1.25 * values.max()


def panel(axes, frame, variant, span, fontsize=7):
    released, trained = frame[RELEASED].to_numpy(), frame[variant].to_numpy()
    diagonal = np.array(span)
    axes.plot(diagonal, diagonal, color="gray", lw=0.7, ls="--", zorder=1)
    axes.plot(diagonal, BAND * diagonal, color="gray", lw=0.5, ls=":", zorder=1)
    axes.plot(diagonal, diagonal / BAND, color="gray", lw=0.5, ls=":", zorder=1)
    axes.scatter(released, trained, s=6, c=COLOR, alpha=0.7, edgecolors="none", zorder=2)

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(span)
    axes.set_ylim(span)
    axes.set_aspect("equal")
    axes.tick_params(labelsize=fontsize, length=2, pad=1.5)

    reading = statistics(frame, variant)
    axes.text(0.04, 0.96, f"{reading['change']:+.1%}\n"
                          f"{reading['within']}/{reading['tasks']} within ±10%",
              transform=axes.transAxes, ha="left", va="top", fontsize=fontsize, linespacing=1.15)


def main_figure():
    """The main text's: one metric, one setting, one panel per variant."""
    import matplotlib.pyplot as plt

    frame = errors(MAIN_METRIC, MAIN_SETTING)
    span = limits(MAIN_METRIC, (MAIN_SETTING,))

    figure, axes = plt.subplots(1, len(VARIANTS), figsize=MAIN_SIZE, sharex=True, sharey=True,
                                layout="constrained")
    for cell, variant in zip(axes, VARIANTS):
        panel(cell, frame, variant, span)
        cell.set_title(TITLE[variant], fontsize=8.5, pad=3)
    axes[0].set_ylabel(f"{MAIN_METRIC}, continued pretraining", fontsize=8)
    figure.supxlabel(f"{MAIN_METRIC}, Chronos-2 (released weights)", fontsize=8)
    return figure


def full_figure():
    """The appendix's: both metrics against both cross-learning settings."""
    import matplotlib.pyplot as plt

    rows = [(metric, setting) for metric in METRICS for setting in SETTINGS]
    spans = {metric: limits(metric, SETTINGS) for metric in METRICS}

    figure, axes = plt.subplots(len(rows), len(VARIANTS), figsize=FULL_SIZE, layout="constrained")
    for row, (metric, setting) in enumerate(rows):
        frame = errors(metric, setting)
        for column, variant in enumerate(VARIANTS):
            cell = axes[row, column]
            panel(cell, frame, variant, spans[metric], fontsize=6.5)
            if row == 0:
                cell.set_title(TITLE[variant], fontsize=8.5, pad=3)
            if column == 0:
                cell.set_ylabel(f"{metric}, {SETTING_LABEL[setting]}\ncontinued pretraining",
                                fontsize=7.5)
            else:
                cell.tick_params(labelleft=False)
            cell.set_xlabel(f"{metric}, released weights", fontsize=7)
    return figure


def summary():
    """Every panel's reading, as a frame, so the numbers can be checked without the figures."""
    rows = []
    for metric in METRICS:
        for setting in SETTINGS:
            frame = errors(metric, setting)
            released = gmean(frame[RELEASED].to_numpy())
            for variant in VARIANTS:
                rows.append({"metric": metric, "setting": setting, "variant": variant,
                             "released": released,
                             "trained": gmean(frame[variant].to_numpy()),
                             **statistics(frame, variant)})
    return pd.DataFrame(rows)


def main():
    style.apply()
    table = summary()
    shown = table.assign(released=table["released"].round(4),
                         trained=table["trained"].round(4),
                         change=table["change"].map("{:+.1%}".format))
    print(shown.drop(columns="tasks").to_string(index=False))

    style.save(main_figure(), "cpt_fevbench")
    style.save(full_figure(), "cpt_fevbench_full")


if __name__ == "__main__":
    main()
