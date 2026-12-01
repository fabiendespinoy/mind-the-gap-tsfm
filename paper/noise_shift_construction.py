"""How the distribution-shift construction acts on one instance (appendix figure).

Four columns of growing displacement, each showing the end of the context and the whole horizon.
Top: the source covariates, each with the range it occupied over the whole context marked. As rho
grows they leave it. Bottom: the target, with its own context range, which does not move -- that is
the point of the construction, and the reason a rising error in the sweep says something about where
the covariates live rather than about the target being extrapolated.

No model appears here; the figure is a property of the data alone.

The instance is the one the sweep figure shows close up, so a reader can carry one example between
the two. The layout and styling are those of the figure in the manuscript, which was drawn before
the shared style existed; `style.apply` is therefore not called.

Usage (from the repository root):
    python -m paper.noise_shift_construction
"""

import numpy as np

from utils import protocol
from experiments.noise_test import runs
from paper import style
from paper.noise_shift_sweep import SEED, case_of

SHOWN = (0.0, 0.5, 1.0, 2.0)
CONTEXT_SHOWN = 96          # trailing context steps drawn; the ranges use the whole context

HORIZON_COLOR = "0.93"
TARGET_COLOR = "black"


def draw(instances, index):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    sources = list(instances[SHOWN[0]].dags[index][0][0])
    colours = [plt.cm.tab10(k) for k in range(len(sources))]
    horizon = protocol.NOISE_HORIZON
    t = np.arange(-CONTEXT_SHOWN, horizon)          # 0 = first horizon step

    figure = plt.figure(figsize=(4.2 * len(SHOWN), 4.3))
    grid = GridSpec(2, len(SHOWN), figure=figure, wspace=0.22, hspace=0.35)
    axes = np.empty((2, len(SHOWN)), dtype=object)

    for column, scale in enumerate(SHOWN):
        instance = instances[scale]
        context = instance.contexts[index].to_numpy()
        future = instance.horizons[index].to_numpy()
        rows = [("Source\ncovariates",
                 [(np.concatenate([context[:, c], future[:, c]]), context[:, c], colour)
                  for c, colour in zip(sources, colours)]),
                ("Target",
                 [(np.concatenate([instance.context_targets[index], instance.truth[index]]),
                   np.asarray(instance.context_targets[index]), TARGET_COLOR)])]

        for row, (label, series) in enumerate(rows):
            axis = axes[row, column] = figure.add_subplot(grid[row, column])
            axis.axvspan(0, horizon, color=HORIZON_COLOR, zorder=0)
            for values, over_context, colour in series:
                axis.plot(t, values[-len(t):], color=colour, lw=0.8, alpha=0.9)
                axis.hlines([over_context.min(), over_context.max()], t[0], t[-1],
                            colors=[colour], linestyles=":", lw=0.9)
            if row == 0:
                axis.set_title(rf"$\rho = {scale:g}$", fontsize=15)
                axis.tick_params(labelbottom=False)
            else:
                axis.set_xlabel("Time step", fontsize=14)
            if column == 0:
                axis.set_ylabel(label, fontsize=14)
            axis.set_xlim(t[0], t[-1])

    # one y-range per row, so the columns compare directly
    for row in axes:
        low = min(axis.get_ylim()[0] for axis in row)
        high = max(axis.get_ylim()[1] for axis in row)
        for axis in row:
            axis.set_ylim(low, high)

    figure.legend(handles=[plt.Line2D([], [], color="0.3", ls=":", lw=0.9, label="Context range"),
                           plt.Rectangle((0, 0), 1, 1, color=HORIZON_COLOR, label="Horizon")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, fontsize=13,
                  frameon=False)
    return figure


def main():
    instances = {scale: runs.build_instances(case_of(scale)) for scale in SHOWN}
    index = SEED
    sources = instances[SHOWN[0]].dags[index][0][0]
    print(f"instance {SEED}: sources {[c + 1 for c in sources]}")

    reference = instances[SHOWN[0]]
    for scale in SHOWN:
        horizon = instances[scale].horizons[index].to_numpy()
        target_moved = np.abs(instances[scale].truth[index] - reference.truth[index]).max()
        span = max(np.ptp(reference.context_targets[index]), 1e-12)
        excursions = []
        for channel in sources:
            low = reference.contexts[index].to_numpy()[:, channel].min()
            high = reference.contexts[index].to_numpy()[:, channel].max()
            out = max(0.0, horizon[:, channel].max() - high, low - horizon[:, channel].min())
            excursions.append(out / max(high - low, 1e-12))
        print(f"  rho={scale:<4} target moved {target_moved / span:.1e} of its context range; "
              f"source excursion beyond context range "
              + ", ".join(f"ch{c + 1}: {e:.2f}" for c, e in zip(sources, excursions)))

    style.save(draw(instances, index), "noise_shift_construction")


if __name__ == "__main__":
    main()
