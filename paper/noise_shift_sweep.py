"""The distribution-shift Noise Test: the sweep, and one instance seen close up.

Left: geometric-mean relMAE over the retained instances against the displacement scale rho, with
the interquartile range shaded, for the three models with a contemporaneous ability for the shift
to take away. TS-ICL and Moirai-1 are omitted -- at rho = 0 they sit at 0.88 and 1.02, so there is
nothing to break and their curves would be flat lines at the floor.

Right: one instance at three scales. The construction holds the target channel fixed and moves only
the source covariates, so the ground truth is identical across the three columns: the top row is
what actually changes, the bottom row the consequence. Every source channel is drawn, each
normalised to its own context range, so the shared band means "inside the range this channel
occupied in the context" and the joint departure reads in one panel. Showing a single source would
misrepresent the construction, which moves them in a compensating combination.

Usage (from the repository root):
    python -m paper.noise_shift_sweep
"""

import numpy as np

from utils import metrics, protocol, results
from utils.protocol import NOISE_COVARIATES
from experiments.noise_test import data, runs, score, shift
from paper import style

SEED = 24               # the instance the manuscript shows
SHOWN = (0.0, 1.0, 2.0)

FIGURE_HEIGHT = 3.05
TRUTH_COLOR = "black"
BAND_COLOR = "0.88"
# Source channels are told apart without borrowing any model's colour.
SOURCE_GREY = ("0.15", "0.45", "0.68")
SOURCE_STYLE = ("-", (0, (4, 1.6)), (0, (1.2, 1.2)))


def case_of(scale):
    return runs.SHIFT_CASES[list(shift.SCALES).index(scale)]


def medians_at(scale, index, root=None):
    """{model: median forecast} for one instance at one scale, from the stored predictions."""
    case = case_of(scale)
    key = (case, data.TARGET)
    out = {}
    for row in runs.SHIFT_RUNS:
        directory = results.run_dir(case, row.model, row.variant, task=runs.TASK, root=root)
        quantiles = results.load_predictions(directory, [key])[key]
        out[row.model] = quantiles[index, protocol.MEDIAN_INDEX, :]
    return out


def draw(curves, instances, medians, index):
    import matplotlib.pyplot as plt

    style.apply()
    figure = plt.figure(figsize=(style.TEXT_WIDTH, FIGURE_HEIGHT))
    outer = figure.add_gridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.30,
                                left=0.085, right=0.995, top=0.90, bottom=0.20)

    # --- left: the sweep -------------------------------------------------------------------
    sweep_axis = figure.add_subplot(outer[0, 0])
    for row in runs.SHIFT_RUNS:
        byscale = curves[row.label]
        scales = [s for s in shift.SCALES if s in byscale]
        centre = [metrics.gmean(byscale[s]) for s in scales]
        low = [np.percentile(byscale[s], 25) for s in scales]
        high = [np.percentile(byscale[s], 75) for s in scales]
        colour = style.MODEL_COLOR[row.model]
        sweep_axis.fill_between(scales, low, high, color=colour, alpha=0.11, lw=0)
        sweep_axis.plot(scales, centre, color=colour, lw=1.4, marker="o", ms=3, zorder=3,
                        label=row.label.split(" (w/o")[0])

    sweep_axis.axhline(1.0, color="0.45", lw=0.8, ls=":", zorder=1)
    for scale in SHOWN:
        sweep_axis.axvline(scale, color="0.85", lw=0.7, zorder=0)
    sweep_axis.set_xlabel(r"$\rho$  (covariate-shift scale)", fontsize=style.FONT)
    sweep_axis.set_ylabel("relMAE  (vs. covariate-blind floor)", fontsize=style.FONT)
    sweep_axis.set_xlim(-0.05, max(shift.SCALES) + 0.05)
    sweep_axis.set_ylim(0, 3.05)
    sweep_axis.tick_params(labelsize=style.TICK)
    sweep_axis.legend(fontsize=6.6, loc="upper left", frameon=False, handlelength=1.6,
                      borderpad=0.2)

    # --- right: the instance, at three scales ----------------------------------------------
    inner = outer[0, 1].subgridspec(2, len(SHOWN), hspace=0.18, wspace=0.12)
    steps = np.arange(protocol.NOISE_HORIZON)
    sources = list(instances[SHOWN[0]].dags[index][0][0])
    context = instances[SHOWN[0]].contexts[index].to_numpy()

    covariate_axes, target_axes = [], []
    for column, scale in enumerate(SHOWN):
        horizon = instances[scale].horizons[index].to_numpy()

        axis = figure.add_subplot(inner[0, column],
                                  sharey=covariate_axes[0] if covariate_axes else None)
        axis.axhspan(0.0, 1.0, color=BAND_COLOR, lw=0, zorder=0)
        for k, channel in enumerate(sources):
            low, high = context[:, channel].min(), context[:, channel].max()
            scaled = (horizon[:, channel] - low) / max(high - low, 1e-12)
            axis.plot(steps, scaled, color=SOURCE_GREY[k % len(SOURCE_GREY)], lw=0.75,
                      ls=SOURCE_STYLE[k % len(SOURCE_STYLE)], zorder=2)
        axis.set_title(rf"$\rho = {scale:g}$", fontsize=7.5, pad=3)
        covariate_axes.append(axis)

        axis = figure.add_subplot(inner[1, column],
                                  sharey=target_axes[0] if target_axes else None)
        axis.plot(steps, instances[scale].truth[index], color=TRUTH_COLOR, lw=1.0,
                  ls=(0, (3, 2.2)), zorder=5)
        for row in runs.SHIFT_RUNS:
            axis.plot(steps, medians[scale][row.model], color=style.MODEL_COLOR[row.model],
                      lw=0.9, zorder=3)
        if column == len(SHOWN) // 2:
            axis.set_xlabel("Horizon step", fontsize=style.TICK)
        target_axes.append(axis)

    for axis in covariate_axes + target_axes:
        axis.tick_params(labelsize=6, length=2)
        axis.set_xlim(steps[0], steps[-1])
    for axis in covariate_axes:
        axis.set_xticklabels([])
        axis.set_yticks([0.0, 1.0])
    for axis in covariate_axes[1:]:
        # sharey makes set_yticklabels([]) leak back onto the shared axis; labelleft is the robust
        # switch
        axis.tick_params(labelleft=False)
    for axis in target_axes:
        axis.set_yticks([])         # absolute target values carry no meaning here
    covariate_axes[0].set_yticklabels(["0", "1"], fontsize=6)
    covariate_axes[0].set_ylabel("Source covariates", fontsize=6.8)
    target_axes[0].set_ylabel("Target", fontsize=6.8)

    handles = [plt.Line2D([], [], color=TRUTH_COLOR, lw=1.0, ls=(0, (3, 2.2)),
                          label="Ground truth")]
    handles += [plt.Line2D([], [], color=style.MODEL_COLOR[row.model], lw=1.1,
                           label=row.label.split(" (w/o")[0]) for row in runs.SHIFT_RUNS]
    handles += [plt.Line2D([], [], color=SOURCE_GREY[k], lw=0.75, ls=SOURCE_STYLE[k],
                           label=f"source ch. {channel + 1}")
                for k, channel in enumerate(sources)]
    handles += [plt.Rectangle((0, 0), 1, 1, color=BAND_COLOR, label="range seen in context")]
    figure.legend(handles=handles, fontsize=6.0, ncol=len(handles), loc="lower center",
                  bbox_to_anchor=(0.5, -0.005), frameon=False, handlelength=1.7,
                  columnspacing=1.3)
    return figure


def main():
    curves, missing, mask = score.sweep(runs.SHIFT_CASES, shift.SCALES,
                                        shift.retained)
    if missing:
        raise SystemExit("not yet run: " + ", ".join(f"{row.model}/{case}"
                                                     for row, case in missing))

    index = SEED       # instances are seeds 0 .. N-1, so the seed is its own index
    if not mask[index]:
        raise SystemExit(f"seed {SEED} has a single-source target and carries no shift")

    instances = {scale: runs.build_instances(case_of(scale)) for scale in SHOWN}
    medians = {scale: medians_at(scale, index) for scale in SHOWN}

    sources = instances[SHOWN[0]].dags[index][0][0]
    print(f"instance {SEED}: {len(sources)} sources "
          f"{[c + 1 for c in sources]}, {int(mask.sum())} instances retained of {len(mask)}")
    for row in runs.SHIFT_RUNS:
        print(f"  {row.label:<38} "
              + "  ".join(f"rho={s:g}: "
                          f"{metrics.relmae(medians[s][row.model], instances[s].truth[index], instances[s].context_targets[index]):.2f}"
                          for s in SHOWN))

    # the distractor channels must be untouched wherever the shift is applied
    for scale in SHOWN:
        distractors = [c for c in range(NOISE_COVARIATES) if c not in sources]
        moved = np.abs(instances[scale].horizons[index].to_numpy()[:, distractors]
                       - instances[SHOWN[0]].horizons[index].to_numpy()[:, distractors]).max()
        assert moved == 0.0, f"rho={scale}: a distractor channel moved by {moved:.2e}"
    print("distractor channels verified identical across the shown scales")

    style.save(draw(curves, instances, medians, index), "noise_shift_sweep")


if __name__ == "__main__":
    main()
