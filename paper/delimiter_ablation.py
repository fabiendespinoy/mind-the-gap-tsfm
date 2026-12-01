"""The NaN-delimiter length ablation figure.

Two panels sharing one x axis. The left shows relMAE outright, so its L=0 and L=64 points correspond
to the main table's Chronos-2 rows at seed 42 (the table averages three seeds); the right divides
each case by its own value at L=0, so the four cases -- whose absolute levels differ several-fold --
become comparable and "a short delimiter is worse than none at all" is simply everything above 1.

Both vertical rules mark lengths worth reading against: one patch of the model's tokenizer, and the
length used everywhere else in the paper. L=72 is deliberately patch-misaligned and is drawn hollow.

Usage (from the repository root):
    python -m paper.delimiter_ablation
"""

import matplotlib.pyplot as plt

from experiments.nowcasting import runs, table
from experiments.nowcasting.runs import Run
from paper import style

PATCH = 16              # Chronos-2's patch length, so L=64 is four patches and L=72 is four and a half
LABELLED = {0, 1, 4, 16, 64, 256}
ZERO_AT = 0.5           # where L=0 sits on a log axis


def build():
    """relMAE by delimiter length and test case, for the open-weight model at the default seed."""
    sweep = [Run("Chronos-2", "chronos2", "zero-shot", L) for L in runs.DELIMITER_SWEEP]
    frame = table.build("relmae", table_runs=sweep, seeds=(runs.DEFAULT_SEED,))
    return frame.droplevel("model")


def draw(frame):
    style.apply()
    lengths = list(frame.index)
    x = [L if L > 0 else ZERO_AT for L in lengths]
    misaligned = lengths.index(72)
    relative = frame / frame.loc[0]

    figure, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.3), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.03, h_pad=0.02)

    for axis, data, label in ((axes[0], frame, "relMAE"),
                              (axes[1], relative, "relMAE / relMAE at $L=0$")):
        if axis is axes[1]:
            axis.axhspan(1.0, data.to_numpy().max() * 1.03, color="0.92", zorder=0)
            axis.axhline(1.0, color="gray", lw=0.8)
            # the right end of the band is empty -- every case is below 1 there -- so the label fits
            axis.text(max(x), 1.015, "worse than no delimiter ", fontsize=style.ANNOTATION,
                      color="gray", va="bottom", ha="right")
        for case in frame.columns:
            colour = style.CASE_COLOR[case]
            axis.plot(x, data[case], marker="o", ms=3, lw=1.2, color=colour,
                      label=style.CASE_LABEL[case], zorder=3)
            axis.plot(x[misaligned], data[case].iloc[misaligned], "o", ms=5.5,
                      mfc="white", mec=colour, mew=1.1, zorder=4)
        axis.axvline(PATCH, color="gray", lw=0.8, ls="--", zorder=1)
        axis.axvline(64, color="gray", lw=0.8, ls=":", zorder=1)
        axis.set_xscale("log")
        axis.set_xticks(x)
        axis.set_xticklabels([str(L) if L in LABELLED else "" for L in lengths])
        axis.set_xlabel("NaN-delimiter length $L$ (steps)", fontsize=style.FONT)
        axis.set_ylabel(label, fontsize=style.FONT)
        axis.tick_params(labelsize=style.TICK)

    for position, text in ((PATCH, "one patch"), (64, "$L=64$")):
        axes[0].annotate(text, xy=(position, axes[0].get_ylim()[1]), xytext=(1.5, -1),
                         textcoords="offset points", fontsize=style.ANNOTATION, color="gray",
                         va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, fontsize=style.LEGEND, ncol=len(labels),
                  loc="outside lower center", frameon=False, handlelength=1.6,
                  columnspacing=1.4, handletextpad=0.5, borderaxespad=0.1)
    return figure


def main():
    frame = build()
    print(frame.round(3).to_string(), "\n")
    for case in frame.columns:
        best = frame[case].idxmin()
        print(f"{style.CASE_LABEL[case]:10s} best at L={best:<4d} "
              f"({frame.loc[best, case]:.3f} against {frame.loc[0, case]:.3f} at L=0); "
              f"L=72 is {100 * (frame.loc[72, case] / ((frame.loc[64, case] + frame.loc[128, case]) / 2) - 1):+.1f}% "
              f"against the mean of its neighbours")
    print()
    style.save(draw(frame), "delimiter_ablation")


if __name__ == "__main__":
    main()
