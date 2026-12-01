"""The oracle-context-probe figure.

Four panels: two instances from different domains, each without the NaN delimiter and with it. In
every panel the reference context runs to the left of zero and the window to be produced to the
right, and the reference context already contains the answer -- so a model that reads across the
seam continues the context, while one that takes the delimiter as a break recovers the target.

Only medians are drawn. Three overlapping prediction bands crowded the panels without adding to the
point, which is where each median sits against the ground truth rather than how wide its interval
is; the quantiles stay in the stored predictions if a band is ever wanted back.

Usage (from the repository root):
    python -m paper.oracle_probe
"""

import numpy as np

from utils import metrics, protocol, results
from experiments.nowcasting import oracle_probe
from paper import style

MODELS = [("chronos2", "Chronos-2"), ("tsicl", "TS-ICL (impute)"), ("tirex2", "TiRex-2")]

CONTEXT_COLOR = "steelblue"
TRUTH_COLOR = "black"
DELIMITER_COLOR = "0.80"

FIGURE_HEIGHT = 2.5
# Jena's tick labels (981.25 ...) are far wider than Revs' (0.0 ... 2.5), so each pair needs its own
# left margin to keep the y-label clear of the panel beside it.
LEFT_MARGIN = {"revs": 0.13, "jena": 0.21}


def median_of(case, model, delimiter):
    variant = oracle_probe.MODELS[model]
    directory = results.run_dir(case, model, variant, delimiter, task=oracle_probe.TASK)
    target = oracle_probe.CASES[case]["target"]
    predictions = results.load_predictions(directory, [(case, target)])
    return predictions[(case, target)][0, protocol.MEDIAN_INDEX, :]


def draw():
    import matplotlib.pyplot as plt

    style.apply()
    period = oracle_probe.PERIOD
    delimiters = oracle_probe.DELIMITERS
    # Panel widths follow their time spans, so a step is the same physical width everywhere and the
    # L = 0 panels carry no dead space on the left.
    spans = [delimiter + 2 * period for delimiter in delimiters]

    figure = plt.figure(figsize=(style.TEXT_WIDTH, FIGURE_HEIGHT))
    subfigures = np.atleast_1d(figure.subfigures(1, len(oracle_probe.CASES), wspace=0.10))

    for subfigure, (case, spec) in zip(subfigures, oracle_probe.CASES.items()):
        axes = np.atleast_1d(subfigure.subplots(1, len(delimiters), sharey=True,
                                                gridspec_kw={"width_ratios": spans,
                                                             "wspace": 0.07}))
        for axis, delimiter in zip(axes, delimiters):
            reference, _, truth = oracle_probe.instance(case, delimiter)
            context = reference[spec["target"]].to_numpy()
            horizon = np.arange(period)

            if delimiter > 0:
                axis.axvspan(-delimiter, 0, color=DELIMITER_COLOR, alpha=0.55, lw=0,
                             label="NaN delimiter")
            axis.plot(np.arange(-len(context), 0), context, color=CONTEXT_COLOR, lw=0.9,
                      label="Reference context (target)")
            axis.plot(horizon, truth, color=TRUTH_COLOR, lw=1.0, ls=(0, (3, 2.2)), zorder=6,
                      label="Ground truth")
            for model, name in MODELS:
                axis.plot(horizon, median_of(case, model, delimiter),
                          color=style.MODEL_COLOR[model], lw=0.9, zorder=4, label=name)
            axis.axvline(0, color="gray", lw=0.7, ls=":", zorder=1)
            axis.set_xlim(-len(context), period - 1)
            axis.set_title(rf"$L = {delimiter}$", fontsize=8.5, pad=3)
            axis.tick_params(labelsize=style.TICK)

        # the y-label carries the case, so the titles stay to the delimiter length alone
        axes[0].set_ylabel(f"{spec['label']} ({spec['target']})", fontsize=style.FONT)
        subfigure.subplots_adjust(bottom=0.30, top=0.86, left=LEFT_MARGIN[case], right=0.99)

    handles, labels = [], []
    for axis in figure.get_axes():
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    figure.supxlabel("Time step", fontsize=style.FONT, y=0.135)
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=6.8,
                  bbox_to_anchor=(0.5, -0.01), frameon=False, handlelength=1.6, columnspacing=1.2)
    return figure


def main():
    for case, spec in oracle_probe.CASES.items():
        for model, name in MODELS:
            scores = []
            for delimiter in oracle_probe.DELIMITERS:
                reference, _, truth = oracle_probe.instance(case, delimiter)
                scores.append(metrics.relmae(median_of(case, model, delimiter), truth,
                                             reference[spec["target"]].to_numpy()))
            without, with_delimiter = scores
            verdict = "helps" if with_delimiter < without else "HURTS"
            print(f"{spec['label']:>5}  {name:<18} relMAE {without:.3f} -> {with_delimiter:.3f}  "
                  f"({100 * (1 - with_delimiter / without):+.0f}%, {verdict})")
    print()
    style.save(draw(), "oracle_probe")


if __name__ == "__main__":
    main()
