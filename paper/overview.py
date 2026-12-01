"""The paper's argument in one figure, the manuscript's overview.

Three columns, one per stage of the argument, each with the task on top and what it shows below:

    (a) covariate-informed forecasting   (d) on fev-bench the models sit within a factor of one
        the target's history runs            another, so a general benchmark does not separate them
        up to the horizon
    (b) the Noise Test                   (e) the same models separate over two orders of magnitude
        the target is a function of          once only cross-variate skill is left
        i.i.d. covariates
    (c) nowcasting                       (f) the delimiter and continued pretraining each lower
        the target is observed only          relMAE on all four cases
        in a disjoint context

Panels (d) and (e) share one x-axis, which is the comparison the figure exists to make. Both are a
geometric mean of per-task error ratios against a covariate-blind reference -- seasonal naive in
(d), the context-median predictor in (e) -- so the axis means the same thing in both, and the
difference between a panel whose bars are indistinguishable and one that spans two decades is the
figure's claim.

(e) and (f) are scored here from the stored predictions, so they cannot drift from the
contemporaneous Noise Test table or the nowcasting table. (d) is the published fev-bench
leaderboard, which is not reproducible from this
repository; Chronos-2's entry is recomputed from `data/fevbench/` and checked against the quoted
value, which pins down the aggregation and the cross-learning setting behind the rest of the row.

The three schematics are drawn rather than imported, so the whole figure is one save with one set
of fonts. One relation generates the target in all three, and the stretch (a) forecasts is the same
data as the current context of (c), drawn identically -- the columns differ in what the model is
shown, never in what it has to find.

Usage (from the repository root):
    python -m paper.overview
"""

import numpy as np
from matplotlib.gridspec import GridSpec

from data.fevbench import read as fevbench
from utils import metrics
from experiments.noise_test import runs as noise_runs, score as noise_score
from experiments.nowcasting import runs as nowcast_runs, table as nowcast_table
from paper import style

FIGURE_SIZE = (style.TEXT_WIDTH, 3.9)

# The five models, in Noise-Test order: best cross-variate skill first.
MODELS = ("tabpfn", "chronos2", "tirex2", "tsicl", "moirai1")
LABEL = {"tabpfn": "TabPFN-TS-3", "chronos2": "Chronos-2", "tirex2": "TiRex-2",
         "tsicl": "TS-ICL", "moirai1": "Moirai-1 (large)"}

# The Noise Test configuration each model contributes to (e). TS-ICL is shown in the better of its
# two, so the panel understates no model's cross-variate skill.
NOISE_VARIANT = {"tabpfn": "zero-shot", "chronos2": "zero-shot", "tirex2": "zero-shot",
                 "tsicl": "impute", "moirai1": "large"}

# The fev-bench leaderboard (AutoGluon, 2026), MASE skill score, accessed 2026-09-23. Not
# reproducible here -- the benchmark downloads its own datasets and runs every model -- so the row
# is quoted, and `LEADERBOARD_CHECK` is the entry this repository can recompute. Moirai-1 is not
# ranked on the leaderboard.
LEADERBOARD = {"chronos2": 0.355, "tirex2": 0.337, "tsicl": 0.311, "tabpfn": 0.306}
LEADERBOARD_CHECK = ("chronos2", fevbench.name("zero-shot"), 5e-4)

# The three nowcasting configurations of (f): what the delimiter buys, and what continued
# pretraining adds on top of it.
NOWCAST_RUNS = (("no delimiter", "zero-shot", 0, "#f6bf8c"),
                ("NaN delimiter", "zero-shot", 64, "#e8893a"),
                ("+ continued pretraining", "cpt-targeted", 64, "#a33d03"))

# Shared visual grammar of the three schematics.
C_TARGET = "#1f4e79"        # the target channel where it is observed
C_COV = "#d95f02"           # covariates
C_UNKNOWN = "#b0b0b0"       # the withheld stretch of the target
C_CONTEXT = "#e8eef5"
C_HORIZON = "#fdece0"
C_REFERENCE = "#e4efe4"     # a different recording
C_DELIMITER = "#f2f2f2"

FS_TICK, FS_PANEL, FS_HEAD, FS_NOTE = 6.5, 8, 8.5, 6.5
XLIM = (0.004, 6.0)         # shared by (d) and (e)

CONTEXT_LENGTH, HORIZON_LENGTH = 120, 45        # (a) and (b)
REFERENCE_LENGTH, DELIMITER_LENGTH = 95, 26     # (c)
HORIZON = slice(CONTEXT_LENGTH, CONTEXT_LENGTH + HORIZON_LENGTH)

ROW_Y = {"target": 2.2, "cov": (1.25, 0.4)}
AMPLITUDE = 0.33


# --- the measured panels ------------------------------------------------------------------------

def noise_test(root=None):
    """{model: gmean relMAE} for (e), scored from the stored contemporaneous predictions."""
    rows = tuple(row for row in noise_runs.TABLE_RUNS
                 if NOISE_VARIANT.get(row.model) == row.variant)
    scores, missing, _ = noise_score.scores(rows=rows)
    if missing:
        raise SystemExit("not yet run: "
                         + ", ".join(f"{row.model}/{row.variant}" for row in missing))
    by_label = {row.label: row.model for row in rows}
    return {by_label[label]: metrics.gmean(values) for label, values in scores.items()}


def leaderboard():
    """{model: MASE relative to seasonal naive} for (d), with the one entry we can check checked."""
    model, run, tolerance = LEADERBOARD_CHECK
    recomputed, covered = fevbench.skill(run)
    if abs(recomputed - LEADERBOARD[model]) > tolerance:
        raise SystemExit(f"{run}: the leaderboard quotes {LEADERBOARD[model]}, the stored scores "
                         f"give {recomputed:.4f} over {covered} tasks")
    print(f"fev-bench: {LABEL[model]} recomputed at {recomputed:.4f} over {covered} tasks "
          f"against the quoted {LEADERBOARD[model]}")
    return {name: (1.0 - LEADERBOARD[name] if name in LEADERBOARD else None) for name in MODELS}


def nowcasting():
    """{label: relMAE per case} for (f), scored from the stored nowcasting predictions."""
    out = {}
    for label, variant, delimiter, _ in NOWCAST_RUNS:
        run = next(r for r in nowcast_runs.TABLE_RUNS
                   if r.model == "chronos2" and r.variant == variant and r.delimiter == delimiter)
        out[label] = np.array([nowcast_table.cell(case, run) for case in nowcast_runs.CASES])
    return out


# --- the schematics -----------------------------------------------------------------------------

def relation(first, second):
    """The cross-variate relation shared by all three schematics."""
    return 0.60 * first + 0.50 * second


def smooth(n, period, phase, seed, texture=0.10, offset=0.0):
    steps = np.arange(n)
    return (np.sin(2 * np.pi * steps / period + phase)
            + texture * np.random.RandomState(seed).randn(n) + offset)


def rough(n, period, phase, seed, texture=0.16, offset=0.45, amplitude=0.75):
    """A visibly different kind of recording, for the reference context of (c).

    It has to read as another recording rather than as a continuation of the current window, so it
    drifts and carries a second, incommensurate period.
    """
    steps = np.arange(n)
    shape = (0.9 * np.sin(2 * np.pi * steps / period + phase)
             + 0.5 * np.sin(2 * np.pi * steps / (period * 0.37) + 2 * phase)
             + 0.45 * steps / n)
    return amplitude * (shape + texture * np.random.RandomState(seed).randn(n)) + offset


def series():
    """The three recordings the schematics draw, each a target and its two covariates.

    A is the recording (a) forecasts, and its horizon stretch is reused verbatim as the current
    context of (c). B is the different recording (c) takes its reference context from, offset in
    level. N replaces the smooth channels with noise, which is the Noise Test.
    """
    span = CONTEXT_LENGTH + HORIZON_LENGTH
    recordings = {
        "A": [smooth(span, 31, 1.1, 2), smooth(span, 46, 2.4, 3)],
        "B": [rough(REFERENCE_LENGTH, 44, 0.9, 22), rough(REFERENCE_LENGTH, 63, 2.1, 23)],
        "N": [0.7 * np.random.RandomState(11).randn(span),
              0.7 * np.random.RandomState(12).randn(span)],
    }
    built = {key: (covariates, relation(*covariates)) for key, covariates in recordings.items()}

    for key, (covariates, target) in built.items():
        assert np.allclose(target, relation(*covariates)), f"{key}: the target is not the relation"
    assert not np.allclose(recordings["A"][0][:REFERENCE_LENGTH], recordings["B"][0]), \
        "the reference recording must differ from the one being predicted"
    return built


def draw_curve(axes, x, values, row, scale, **kwargs):
    axes.plot(x, row + AMPLITUDE * values / scale, **kwargs)


def draw_block(axes, recordings, x, key, window, scales, target=True):
    """The covariate rows of `key` over `window`, and optionally its target row."""
    covariates, values = recordings[key]
    for row, channel in zip(ROW_Y["cov"], covariates):
        draw_curve(axes, x, channel[window], row, scales["cov"], color=C_COV, lw=0.9, alpha=0.85)
    if target:
        draw_curve(axes, x, values[window], ROW_Y["target"], scales["target"],
                   color=C_TARGET, lw=1.0)


def brace(axes, start, end, label, y=-0.12, ends=None):
    """A flat bracket under the axis, labelling a stretch of time.

    `ends` names the endpoints. The letter is what tells the reader whether two stretches lie on
    one time line or on two disjoint ones.
    """
    axes.plot([start, end], [y, y], color="0.35", lw=0.7, clip_on=False)
    for position in (start, end):
        axes.plot([position, position], [y - 0.06, y + 0.06], color="0.35", lw=0.7, clip_on=False)
    axes.text(0.5 * (start + end), y - 0.17, label, ha="center", va="top",
              fontsize=FS_NOTE, color="0.25")
    if ends:
        pad = 0.03 * (end - start)      # keep the labels of adjacent braces off each other
        for position, text, align in ((start + pad, ends[0], "left"),
                                      (end - pad, ends[1], "right")):
            axes.text(position, y + 0.12, text, ha=align, va="bottom", fontsize=5.8, color="0.45")


def withheld(axes, start, end, y):
    """The stretch of the target the model has to produce: flat, dotted, and marked."""
    axes.plot([start, end], [y, y], color=C_UNKNOWN, lw=1.0, ls=(0, (1.5, 1.5)))
    axes.text(0.5 * (start + end), y + 0.30, "?", ha="center", va="center", fontsize=8,
              color="0.35", fontweight="bold")


def frame(axes, letter, note):
    axes.set_ylim(-0.38, 2.75)
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.text(0.5, 1.04, letter, transform=axes.transAxes, ha="center", va="bottom",
              fontsize=FS_PANEL, fontweight="bold")
    axes.text(0.5, -0.13, note, transform=axes.transAxes, ha="center", va="top",
              fontsize=FS_NOTE, color="0.25", linespacing=1.25)
    axes.text(-6, ROW_Y["target"], "target", ha="right", va="center", fontsize=FS_NOTE,
              color=C_TARGET)
    axes.text(-6, np.mean(ROW_Y["cov"]), "covariates", ha="right", va="center", fontsize=FS_NOTE,
              color=C_COV)


def panel_forecasting(axes, recordings, scales):
    context, horizon = CONTEXT_LENGTH, HORIZON_LENGTH
    axes.axvspan(0, context, color=C_CONTEXT, lw=0, zorder=0)
    axes.axvspan(context, context + horizon, color=C_HORIZON, lw=0, zorder=0)

    draw_block(axes, recordings, np.arange(context), "A", slice(0, context), scales)
    draw_block(axes, recordings, np.arange(context, context + horizon), "A", HORIZON, scales,
               target=False)
    withheld(axes, context, context + horizon, ROW_Y["target"])
    axes.axvline(context, color="0.45", lw=0.8, ls=":")
    brace(axes, 0, context, "context", ends=("$t_{-C+1}$", "$t_0$"))
    brace(axes, context, context + horizon, "horizon", ends=("$t_1$", "$t_H$"))
    axes.set_xlim(-6, context + horizon)
    frame(axes, "(a)", "the target's own history runs\nright up to the horizon")


def panel_noise_test(axes, recordings, scales):
    context, horizon = CONTEXT_LENGTH, HORIZON_LENGTH
    axes.axvspan(0, context, color=C_CONTEXT, lw=0, zorder=0)
    axes.axvspan(context, context + horizon, color=C_HORIZON, lw=0, zorder=0)

    draw_block(axes, recordings, np.arange(context), "N", slice(0, context), scales)
    draw_block(axes, recordings, np.arange(context, context + horizon), "N", HORIZON, scales,
               target=False)
    withheld(axes, context, context + horizon, ROW_Y["target"])
    axes.axvline(context, color="0.45", lw=0.8, ls=":")
    brace(axes, 0, context, "context")
    brace(axes, context, context + horizon, "horizon")
    axes.set_xlim(-6, context + horizon)
    frame(axes, "(b)", "the target has no self-structure")


def panel_nowcasting(axes, recordings, scales):
    reference, gap, horizon = REFERENCE_LENGTH, DELIMITER_LENGTH, HORIZON_LENGTH
    axes.axvspan(0, reference, color=C_REFERENCE, lw=0, zorder=0)
    axes.axvspan(reference, reference + gap, facecolor=C_DELIMITER, lw=0, zorder=0,
                 hatch="////", edgecolor="#cccccc")
    axes.axvspan(reference + gap, reference + gap + horizon, color=C_HORIZON, lw=0, zorder=0)

    draw_block(axes, recordings, np.arange(reference), "B", slice(0, reference), scales)
    draw_block(axes, recordings, np.arange(reference + gap, reference + gap + horizon),
               "A", HORIZON, scales, target=False)        # the same stretch (a) forecasts
    withheld(axes, reference + gap, reference + gap + horizon, ROW_Y["target"])
    for position in (reference, reference + gap):
        axes.axvline(position, color="0.45", lw=0.8, ls=":")
    for offset in (-2.5, 2.5):          # axis-break slashes: time does not run through the gap
        middle = reference + 0.5 * gap + offset
        axes.plot([middle - 2, middle + 2], [-0.19, -0.05],
                  color="0.35", lw=0.7, clip_on=False, solid_capstyle="round")
    brace(axes, 0, reference, "reference context", ends=("$s_1$", "$s_C$"))
    brace(axes, reference + gap, reference + gap + horizon, "current context",
          ends=("$t_1$", "$t_H$"))
    axes.text(reference + 0.5 * gap, 1.35, "NaN delimiter", ha="center", va="center",
              rotation=90, fontsize=FS_NOTE, color="0.4")
    axes.set_xlim(-6, reference + gap + horizon)
    frame(axes, "(c)", "the target is only observed\nin a disjoint context")


def model_bars(axes, values, title, xlabel, baseline, subtitle=None):
    """One of the two bar panels that share the x-axis.

    Both panels list the models in the same order, which is the Noise Test ranking, so a model
    keeps its row across the two and the reader compares rows rather than re-finding a name.
    """
    positions = np.arange(len(MODELS))[::-1]
    for position, name in zip(positions, MODELS):
        value = values[name]
        axes.text(XLIM[0] * 1.15, position + 0.24, LABEL[name], va="bottom", ha="left",
                  fontsize=FS_NOTE, color="0.2")
        if value is None:
            axes.text(XLIM[0] * 1.15, position - 0.08, "not ranked", va="center", ha="left",
                      fontsize=FS_NOTE, color="0.55", style="italic")
            continue
        axes.barh(position, value, height=0.42, color=style.MODEL_COLOR[name], zorder=2)
        inside = value > 0.5
        axes.text(value * (0.94 if inside else 1.2), position, f"{value:.3f}", va="center",
                  ha="right" if inside else "left", fontsize=FS_NOTE,
                  color="white" if inside else "0.35", zorder=3)

    axes.axvline(1.0, color="0.35", lw=0.9, ls="--", zorder=3)
    axes.text(1.25, len(MODELS) - 1.35, baseline, fontsize=FS_NOTE, color="0.3",
              ha="left", va="center", linespacing=1.1)
    ranked = [value for value in values.values() if value is not None]
    axes.text(1.25, 0.15, f"best/worst\n= {max(ranked) / min(ranked):.3g}$\\times$",
              fontsize=FS_NOTE, color="0.2", ha="left", va="center", linespacing=1.15)

    axes.set_xscale("log")
    axes.set_xlim(*XLIM)
    axes.set_ylim(-0.6, len(MODELS) - 0.15)
    axes.set_yticks([])
    axes.set_xticks([0.01, 0.1, 1.0])
    axes.set_xticklabels(["0.01", "0.1", "1"], fontsize=FS_TICK)
    axes.tick_params(length=2, pad=1.5)
    axes.set_xlabel(xlabel, fontsize=FS_NOTE, labelpad=1)
    for spine in ("top", "right", "left"):
        axes.spines[spine].set_visible(False)
    axes.set_title(title, fontsize=FS_PANEL, pad=11)
    if subtitle:
        axes.text(0.5, 1.015, subtitle, transform=axes.transAxes, ha="center", va="bottom",
                  fontsize=FS_NOTE - 0.5, color="0.35")


def panel_nowcast_bars(axes, scores):
    positions = np.arange(len(nowcast_runs.CASES))
    width = 0.26
    for index, (label, _, _, color) in enumerate(NOWCAST_RUNS):
        axes.bar(positions + (index - 1) * width, scores[label], width=width, color=color,
                 label=label, zorder=2)
    axes.set_xticks(positions)
    axes.set_xticklabels([style.CASE_LABEL[case].replace(" (", "\n(")
                          for case in nowcast_runs.CASES], fontsize=FS_NOTE)
    axes.tick_params(labelsize=FS_TICK, length=2, pad=1.5)
    axes.set_ylim(0, 0.68)
    axes.set_yticks([0, 0.2, 0.4, 0.6])
    axes.set_ylabel("relMAE", fontsize=FS_NOTE, labelpad=1)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    axes.legend(fontsize=FS_NOTE, frameon=False, loc="upper left", handlelength=1.1,
                handletextpad=0.4, borderpad=0.1, labelspacing=0.25)
    axes.set_title("(f) Chronos-2 on Nowcasting", fontsize=FS_PANEL, pad=11)


HEADINGS = ("Covariate-informed forecasting", "Noise Test  (Section 3)",
            "Nowcasting  (Sections 4–5)")


def draw(noise, fev, nowcast):
    import matplotlib.pyplot as plt

    style.apply()
    recordings = series()
    # One display scale per row, shared by every panel, so a stretch drawn twice is the same curve
    # and no panel can manufacture or hide a relation by scaling.
    scales = {"cov": max(np.abs(channel).max()
                         for covariates, _ in recordings.values() for channel in covariates),
              "target": max(np.abs(target).max() for _, target in recordings.values())}

    figure = plt.figure(figsize=FIGURE_SIZE)
    grid = GridSpec(2, 3, figure=figure, height_ratios=[1.0, 1.35], hspace=0.58, wspace=0.34,
                    left=0.085, right=0.985, top=0.9, bottom=0.105)

    schematics = [figure.add_subplot(grid[0, column]) for column in range(3)]
    panel_forecasting(schematics[0], recordings, scales)
    panel_noise_test(schematics[1], recordings, scales)
    panel_nowcasting(schematics[2], recordings, scales)

    model_bars(figure.add_subplot(grid[1, 0]), fev, "(d) fev-bench",
               "MASE relative to seasonal naive", "seasonal\nnaive")
    model_bars(figure.add_subplot(grid[1, 1]), noise, "(e) Noise Test",
               "relMAE relative to the context median", "covariate-blind\nfloor",
               subtitle="(contemporaneous)")
    panel_nowcast_bars(figure.add_subplot(grid[1, 2]), nowcast)

    for axes, heading in zip(schematics, HEADINGS):
        box = axes.get_position()
        figure.text(0.5 * (box.x0 + box.x1), 0.972, heading, ha="center", va="center",
                    fontsize=FS_HEAD, fontweight="bold")
    return figure


def main():
    noise = noise_test()
    fev = leaderboard()
    nowcast = nowcasting()

    ranked = [value for value in fev.values() if value is not None]
    print(f"\n(d) fev-bench, MASE against seasonal naive, best/worst "
          f"{max(ranked) / min(ranked):.3g}x")
    for name in MODELS:
        print(f"    {LABEL[name]:20} " + ("not ranked" if fev[name] is None
                                          else f"{fev[name]:.3f}"))
    print(f"(e) Noise Test, best/worst {max(noise.values()) / min(noise.values()):.0f}x")
    for name in MODELS:
        print(f"    {LABEL[name]:20} {noise[name]:.3f}")
    print("(f) nowcasting relMAE")
    for label, values in nowcast.items():
        print(f"    {label:26} " + "  ".join(f"{style.CASE_LABEL[case]} {value:.3f}"
                                             for case, value in zip(nowcast_runs.CASES, values)))

    style.save(draw(noise, fev, nowcast), "overview")


if __name__ == "__main__":
    main()
