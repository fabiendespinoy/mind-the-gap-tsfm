"""One contemporaneous Noise Test instance, beside the table (Section 3.2).

Three of the table's six rows, spanning its two orders of magnitude: TabPFN-TS-3 recovering the
relation almost exactly, Chronos-2 partially, Moirai-1 flat at the covariate-blind floor. The lower
panel carries the absolute error on a log axis, which is what makes that spread visible -- at these
scales the levels panel alone cannot separate relMAE 0.007 from 0.161.

Only the horizon is drawn. The context is i.i.d. noise carrying no within-variate signal, which is
the premise of the test rather than something a reader needs to see, and the six covariates are
white noise too, so the width is better spent on the scored region.

The instance is the most typical one rather than a chosen one: the instance minimising the
worst-case log deviation of any model's relMAE from that model's own median over the set. The
runners-up are printed, so the choice can be inspected.

Usage (from the repository root):
    python -m paper.noise_contemporaneous_example
"""

import numpy as np

from utils import metrics, protocol, results
from experiments.noise_test import data, runs
from paper import style

# model, variant, legend label, z-order. Drawn back to front, with the truth on top of all of them.
MODELS = [("tabpfn", "zero-shot", "TabPFN-TS-3", 5),
          ("chronos2", "zero-shot", "Chronos-2", 4),
          ("moirai1", "large", "Moirai-1 (large)", 2)]

TRUTH_COLOR = "black"
FIGURE_WIDTH = 3.4
# Renders about 3.58 x 1.77 in, an aspect of 2.0, which balances the six-row table beside it in the
# side-by-side float.
FIGURE_HEIGHT = 1.6
# Four entries on one row at this width do not fit at the shared legend size.
LEGEND = 6.4
ERROR_FLOOR = 1e-4      # the log axis needs a positive floor; TabPFN's error reaches below it


def load():
    """The instance set, and per model its median forecasts and per-instance relMAE."""
    instances = data.instances()
    key = (runs.CONTEMPORANEOUS, data.TARGET)
    predictions = {}
    for model, variant, _, _ in MODELS:
        directory = results.run_dir(runs.CONTEMPORANEOUS, model, variant, task=runs.TASK)
        manifest = results.read_manifest(directory)
        if manifest is None:
            raise SystemExit(f"not yet run: {model}/{variant}")
        results.check_protocol(manifest, directory)
        if manifest["instances_sha256"] != instances.fingerprint:
            raise ValueError(f"{directory}: scored a different instance set")
        quantiles = results.load_predictions(directory, [key])[key]
        median = quantiles[:, protocol.MEDIAN_INDEX, :]
        predictions[model] = (median, metrics.relmae(median, instances.truth,
                                                    instances.context_targets))
    return instances, predictions


def typicality(predictions):
    """Per instance, the worst |log(relMAE / that model's median relMAE)| over the models.

    Small means the instance is unremarkable for every model at once, so the panel neither
    flatters nor maligns any of them.
    """
    return np.max([np.abs(np.log(scores / np.median(scores)))
                   for _, scores in predictions.values()], axis=0)


def draw(instances, predictions, index):
    import matplotlib.pyplot as plt

    style.apply()
    truth = instances.truth[index]
    steps = np.arange(len(truth))

    # constrained layout, so the legend below the axes cannot collide with the x-label
    figure, (levels, error) = plt.subplots(2, 1, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
                                          sharex=True, layout="constrained",
                                          gridspec_kw={"height_ratios": [1.9, 1.0]})
    figure.get_layout_engine().set(hspace=0.04, h_pad=0.01, w_pad=0.01)

    for model, _, label, order in MODELS:
        levels.plot(steps, predictions[model][0][index], color=style.MODEL_COLOR[model], lw=1.0,
                    zorder=order, label=label)
    # dashed and on top, so it still reads where a forecast sits on it
    levels.plot(steps, truth, color=TRUTH_COLOR, lw=1.1, ls=(0, (3, 2.2)), zorder=6,
                label="Ground truth")
    levels.set_ylabel("Target", fontsize=style.FONT)
    levels.tick_params(labelsize=style.TICK)

    for model, _, _, order in MODELS:
        deviation = np.abs(predictions[model][0][index] - truth)
        error.semilogy(steps, np.maximum(deviation, ERROR_FLOOR),
                       color=style.MODEL_COLOR[model], lw=1.0, zorder=order)
    error.set_xlim(0, len(truth) - 1)
    error.set_yticks([1e-3, 1e-1])
    error.set_ylabel("|error|", fontsize=style.FONT)
    error.set_xlabel("Horizon step", fontsize=style.FONT)
    error.tick_params(labelsize=style.TICK)

    handles, labels = levels.get_legend_handles_labels()
    figure.legend(handles, labels, fontsize=LEGEND, ncol=len(handles),
                  loc="outside lower center", frameon=False, handlelength=1.7,
                  columnspacing=1.1, handletextpad=0.5, borderaxespad=0.2)
    return figure


def main():
    instances, predictions = load()
    deviation = typicality(predictions)
    order = np.argsort(deviation)

    print(f"most typical instances of {len(instances)}:")
    for index in order[:5]:
        scores = "  ".join(f"{label} {predictions[model][1][index]:.3f}"
                           for model, _, label, _ in MODELS)
        print(f"  instance {index:3d}  deviation {deviation[index]:.3f}   {scores}")

    index = int(order[0])
    print(f"\ndrawing instance {index}; each model's relMAE relative to its own median: "
          + ", ".join(f"{label} {predictions[model][1][index] / np.median(predictions[model][1]):.2f}"
                      for model, _, label, _ in MODELS))
    style.save(draw(instances, predictions, index), "noise_contemporaneous_example")


if __name__ == "__main__":
    main()
