"""X-mind preemption under both views (appendix companion to Figure 4).

Each panel is the left pane of Figure 4 for one cell: relMAE against the same model's univariate
forecast, both sources, swept to alpha = 1. Rows are a model at a lag, in the order of
`runs.XMIND_SWEEPS`; columns are the two views of the covariate over the horizon.

The two Chronos-2 rows differ only in the lag, so they separate lag from model, which Figure 4 --
showing each model at its own lag -- cannot. They also show the horizon covariate's leakage growing
as the lag shrinks: observed, it sits next to the values the horizon copies. The TiRex-2 row is
why Figure 4 shows that model with the covariate observed: withheld, it sits at its univariate
forecast at every alpha.

Usage (from the repository root):
    python -m paper.noise_xmind_appendix
"""

from utils import metrics
from experiments.noise_test import runs, score, xmind
from paper import style

LABEL = {"chronos2": "Chronos-2", "tirex2": "TiRex-2"}
VIEWS = (("withheld", "horizon covariate withheld"), ("observed", "horizon covariate observed"))
FIGURE_HEIGHT = 5.0
SOURCE_STYLE = {"delaware": "-", "nvda": (0, (4, 1.8))}
YLABEL = "relMAE (vs. univariate)"


def curves(model, delta, root=None):
    """{arm: {source: {alpha: gmean ratio}}} for both views of one sweep."""
    arms = runs.XMIND_ARMS[model]
    out = {arm: {} for arm, _ in VIEWS}
    for source in xmind.SOURCES:
        byalpha, missing = score.xmind_curves(source, model, delta, root)
        if missing:
            raise SystemExit("not yet run: " + ", ".join(f"{row.label} on {case}"
                                                         for row, case in missing))
        univariate = byalpha[arms.univariate.label]
        for arm, _ in VIEWS:
            shown = byalpha[getattr(arms, arm).label]
            out[arm][source] = {a: metrics.gmean(shown[a] / univariate[a]) for a in xmind.ALPHAS}
    return out


def draw(sweeps):
    import matplotlib.pyplot as plt

    style.apply()
    figure, axes = plt.subplots(len(runs.XMIND_SWEEPS), len(VIEWS),
                                figsize=(style.TEXT_WIDTH, FIGURE_HEIGHT),
                                sharex=True, sharey=True, constrained_layout=True)
    for r, (model, delta) in enumerate(runs.XMIND_SWEEPS):
        for c, (arm, title) in enumerate(VIEWS):
            axis = axes[r, c]
            for source in xmind.SOURCES:
                points = sweeps[(model, delta)][arm][source]
                alphas = sorted(points)
                axis.plot(alphas, [points[a] for a in alphas], color=style.MODEL_COLOR[model],
                          ls=SOURCE_STYLE[source], lw=1.3, marker="o", ms=2.2, zorder=3)
            axis.axhline(1.0, color="0.45", lw=0.8, ls=":", zorder=1)
            axis.set_title(rf"{LABEL[model]}, $\delta={delta}$, {title}", fontsize=7.6, pad=3)
            axis.set_xlim(-0.02, 1.02)
            axis.set_ylim(0, 1.25)
            axis.tick_params(labelsize=style.TICK)
            if r == len(runs.XMIND_SWEEPS) - 1:
                axis.set_xlabel(r"$\alpha$  (structured share of the covariate's variance)",
                                fontsize=style.TICK - 0.4)
    figure.supylabel(YLABEL, fontsize=style.TICK)
    handles = [plt.Line2D([], [], color="0.35", lw=1.2, ls=SOURCE_STYLE[source],
                          label=xmind.LABELS[source]) for source in xmind.SOURCES]
    figure.legend(handles=handles, fontsize=style.LEGEND - 1, ncol=2, loc="outside lower center",
                  frameon=False, handlelength=2.0)
    return figure


def main():
    sweeps = {(model, delta): curves(model, delta) for model, delta in runs.XMIND_SWEEPS}
    print("relMAE vs univariate at alpha = 0 / 0.95 / 1")
    for (model, delta), arms in sweeps.items():
        for arm, _ in VIEWS:
            for source in xmind.SOURCES:
                points = arms[arm][source]
                print(f"  {LABEL[model]:<10} delta={delta:<3} {arm:<9} {xmind.SHORT[source]:<9}"
                      f"{points[0.0]:.3f} / {points[0.95]:.3f} / {points[1.0]:.3f}")
    style.save(draw(sweeps), "noise_xmind_appendix")


if __name__ == "__main__":
    main()
