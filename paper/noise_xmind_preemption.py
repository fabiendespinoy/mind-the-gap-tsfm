"""X-mind preemption (Section 3.3), Figure 4.

Left: how much of the covariate's use survives as real structure is blended into it, as a geometric
mean over the instances, for Chronos-2 and TiRex-2 on both sources. Right: one Chronos-2 instance per
source at three values of alpha, with the same model's univariate forecast drawn alongside, sharing a
y-scale within a row.

The denominator is the same model's univariate forecast -- no covariate at all -- so 1 reads as "the
covariate bought nothing", the quantity this section is about. The analytic covariate-blind bound,
sqrt(1 - alpha) * sqrt(2/pi), was the alternative and is not used: it assumes a perfect
within-variate extrapolator, which Chronos-2 is not, so near the top of the sweep a curve can sit
within a few percent of it while the covariate is still worth a third of the error. It also goes
to zero as alpha goes to one, which would cut the sweep short.

Each model is shown in the one view it can be asked in, at a lag it reads. Chronos-2 is shown at
delta = 16 with the covariate withheld over the horizon: blending real structure in makes an
observed horizon covariate correlate with its own lagged self, so a model could score well there
without resolving the lag. TiRex-2 is shown at delta = 1 with the covariate observed, because given
the withheld view it forecasts at its univariate forecast at every alpha, alpha = 0 included. Both
views of both models are drawn by `noise_xmind_appendix.py` and printed by
`experiments.noise_test.score xmind`.

No interquartile band: it reports the spread across instances (about 0.4 wide mid-sweep), not the
precision of the plotted mean (a 95% interval about 0.06 wide), and four bands at this size bury
the curves. The right pane drops its interval for the same reason of legibility: what it shows is
the covariate-informed median converging on the univariate one.

Usage (from the repository root):
    python -m paper.noise_xmind_preemption
"""

import numpy as np

from utils import metrics, protocol
from experiments.noise_test import runs, score, xmind
from paper import style

# (model, lag, which arm) for each curve on the left; the right pane draws the first
SHOWN_SWEEPS = (("chronos2", protocol.XMIND_DELTA, "withheld"), ("tirex2", 1, "observed"))
LABEL = {"chronos2": "Chronos-2", "tirex2": "TiRex-2"}
SHOWN = (0.0, 0.30, 0.90)       # the alphas the right pane draws
FIGURE_HEIGHT = 2.05            # two source rows; the three-row version was 3.05
PANEL_TICKS = (0, 8, 15)        # the horizon is short; three ticks keep the columns apart

SOURCE_STYLE = {"delaware": "-", "nvda": (0, (4, 1.8))}
TRUTH_COLOR, UNIVARIATE_COLOR = "black", "0.45"
YLABEL = "relMAE (vs. univariate)"


def sweep(model, delta, arm, root=None):
    """{source: {alpha: gmean ratio}} for one arm, and the per-instance MAEs behind it."""
    arms = runs.XMIND_ARMS[model]
    shown, univariate = getattr(arms, arm).label, arms.univariate.label
    curves, raw = {}, {}
    for source in xmind.SOURCES:
        byalpha, missing = score.xmind_curves(source, model, delta, root)
        if missing:
            raise SystemExit("not yet run: " + ", ".join(f"{row.label} on {case}"
                                                         for row, case in missing))
        curves[source] = {a: metrics.gmean(byalpha[shown][a] / byalpha[univariate][a])
                          for a in xmind.ALPHAS}
        raw[source] = byalpha
    return curves, raw


def typical(values):
    """The instance whose score is nearest the median, on a log scale -- the one to draw."""
    return int(np.argmin(np.abs(np.log(values / np.median(values)))))


def panels_for(raw, model, delta, arm, root=None):
    """{source: {alpha: (truth, median, univariate median)}} for the instance each row shows."""
    arms = runs.XMIND_ARMS[model]
    shown, univariate = getattr(arms, arm), arms.univariate
    out = {}
    for source in xmind.SOURCES:
        reference = SHOWN[1]
        index = typical(raw[source][shown.label][reference]
                        / raw[source][univariate.label][reference])
        chosen = {}
        for value in SHOWN:
            case = xmind.case(source, value, delta)
            quantiles, missing, instances = score.forecasts(case, root, [shown, univariate])
            if missing:
                raise SystemExit(f"not yet run: {missing}")
            chosen[value] = (instances.truth[index],
                             quantiles[shown.label][index][protocol.MEDIAN_INDEX],
                             quantiles[univariate.label][index][protocol.MEDIAN_INDEX])
        out[source] = chosen
        print(f"  {xmind.LABELS[source]}: instance {index}")
    return out


def draw(curves, panels, delta):
    import matplotlib.pyplot as plt

    style.apply()
    figure = plt.figure(figsize=(style.TEXT_WIDTH, FIGURE_HEIGHT))
    outer = figure.add_gridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.30,
                                left=0.10, right=0.995, top=0.90, bottom=0.30)

    # --- left: the sweeps ----------------------------------------------------------------------
    axis = figure.add_subplot(outer[0, 0])
    for model, _, _ in SHOWN_SWEEPS:
        for source in xmind.SOURCES:
            points = curves[model][source]
            alphas = sorted(points)
            axis.plot(alphas, [points[a] for a in alphas], color=style.MODEL_COLOR[model],
                      ls=SOURCE_STYLE[source], lw=1.3, marker="o", ms=2.2, zorder=3)
    axis.axhline(1.0, color="0.45", lw=0.8, ls=":", zorder=1)
    axis.annotate("no use of the covariate", xy=(0.02, 1.0), xytext=(0.02, 1.02),
                  fontsize=style.ANNOTATION, color="0.35", va="bottom")
    axis.set_xlabel(r"$\alpha$  (structured share of the covariate's variance)",
                    fontsize=style.TICK, labelpad=2)
    axis.set_ylabel(YLABEL, fontsize=style.TICK, labelpad=2)
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(0, 1.25)
    axis.tick_params(labelsize=style.TICK)
    # the lag and the view each model is shown in belong in the caption: short labels keep the
    # box narrow enough to sit clear of the curves
    handles = [plt.Line2D([], [], color=style.MODEL_COLOR[model], lw=1.3, label=LABEL[model])
               for model, _, _ in SHOWN_SWEEPS]
    handles += [plt.Line2D([], [], color="0.35", lw=1.1, ls=SOURCE_STYLE[source],
                           label=xmind.SHORT[source]) for source in xmind.SOURCES]
    axis.legend(handles=handles, fontsize=style.LEGEND - 1.2, loc="upper left",
                bbox_to_anchor=(0.0, 0.80), frameon=False, handlelength=1.8,
                borderpad=0.2, labelspacing=0.22)

    # --- right: one Chronos-2 instance per source, at three alphas -----------------------------
    model = SHOWN_SWEEPS[0][0]
    inner = outer[0, 1].subgridspec(len(xmind.SOURCES), len(SHOWN), hspace=0.24, wspace=0.14)
    steps = np.arange(delta)
    for r, source in enumerate(xmind.SOURCES):
        row_axes = []
        for c, value in enumerate(SHOWN):
            truth, median, univariate = panels[source][value]
            panel = figure.add_subplot(inner[r, c], sharey=row_axes[0] if row_axes else None)
            panel.plot(steps, truth, color=TRUTH_COLOR, lw=0.9, ls=(0, (3, 2.2)), zorder=4)
            panel.plot(steps, univariate, color=UNIVARIATE_COLOR, lw=1.0, ls=(0, (1.4, 1.4)),
                       zorder=2)
            panel.plot(steps, median, color=style.MODEL_COLOR[model], lw=1.0, zorder=3)
            if r == 0:
                panel.set_title(rf"$\alpha = {value:g}$", fontsize=7.2, pad=3)
            if c == 0:
                panel.set_ylabel(xmind.SHORT[source], fontsize=6.2, labelpad=2)
            panel.tick_params(labelsize=5.8, length=2, labelleft=False)
            panel.set_xlim(steps[0], steps[-1])
            panel.set_xticks(PANEL_TICKS)
            if r < len(xmind.SOURCES) - 1:
                panel.set_xticklabels([])
            row_axes.append(panel)
        if r == len(xmind.SOURCES) - 1:
            row_axes[len(SHOWN) // 2].set_xlabel("Horizon step", fontsize=6.2, labelpad=2)

    handles = [plt.Line2D([], [], color=TRUTH_COLOR, lw=0.9, ls=(0, (3, 2.2)),
                          label="ground truth"),
               plt.Line2D([], [], color=style.MODEL_COLOR[model], lw=1.0, label=LABEL[model]),
               plt.Line2D([], [], color=UNIVARIATE_COLOR, lw=1.0, ls=(0, (1.4, 1.4)),
                          label="univariate")]
    figure.legend(handles=handles, fontsize=6.2, ncol=3, loc="lower center",
                  bbox_to_anchor=(0.76, 0.045), frameon=False, handlelength=1.7)
    return figure


def main():
    curves, raw = {}, {}
    for model, delta, arm in SHOWN_SWEEPS:
        curves[model], raw[model] = sweep(model, delta, arm)

    print("what the covariate still buys, gmean over the instances")
    for model, delta, arm in SHOWN_SWEEPS:
        for source in xmind.SOURCES:
            points = curves[model][source]
            print(f"  {LABEL[model]:<10} delta={delta:<3} {arm:<9} {xmind.SHORT[source]:<9}"
                  + "  ".join(f"{a:.2f}:{points[a]:.3f}" for a in (0.0, 0.30, 0.50, 0.90, 1.00)))

    model, delta, arm = SHOWN_SWEEPS[0]
    print("\ninstances drawn on the right")
    style.save(draw(curves, panels_for(raw[model], model, delta, arm), delta),
               "noise_xmind_preemption")


if __name__ == "__main__":
    main()
