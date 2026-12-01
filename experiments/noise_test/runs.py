"""The runs that make up the reported Noise Test results.

A run is a model, a variant of it, and a case; the case names the instance set. The labels here are
the row labels of the reported tables, so a table is built from this list rather than from whatever
directories happen to exist.

The rows a case is *scored on* and the rows a table *prints* are two different lists. They coincide
for the contemporaneous table, but the lagged variant needs TabPFN's RunningIndex configuration at
every point of its sweep, including the contemporaneous one, which the contemporaneous table does
not report. `CASES` therefore says what to run and `TABLE_RUNS` what to print, and the reports ask
for the rows they want.
"""

from dataclasses import dataclass
from typing import NamedTuple

from experiments.noise_test import data, lag, offset, shift, xmind

TASK = "noise_test"
OFFSET_TASK = offset.TASK      # its instances are two channels at a different context length, so
                               # its manifests are pinned to their own protocol constants
CONTEMPORANEOUS = "contemporaneous"


@dataclass(frozen=True)
class Row:
    label: str          # row label in the reported table
    model: str
    variant: str

    @property
    def key(self):
        return (self.model, self.variant)


# In the order the reported contemporaneous table lists them, which is by descending cross-variate
# ability per model (TS-ICL's two configurations are kept together, forecast first).
TABLE_RUNS = (
    Row("TabPFN-TS-3 (w/o derived features)", "tabpfn", "zero-shot"),
    Row("Chronos-2", "chronos2", "zero-shot"),
    Row("TiRex-2", "tirex2", "zero-shot"),
    Row("TS-ICL (forecast)", "tsicl", "forecast"),
    Row("TS-ICL (impute)", "tsicl", "impute"),
    Row("Moirai-1 (large)", "moirai1", "large"),
)

# TabPFN with a running-index feature. It exists for the lagged sweep, where the question is
# whether an explicit index lets a same-row regressor join rows that a lag has separated, and it is
# run contemporaneously only to give that sweep its zero point.
RUNNING_INDEX = Row("TabPFN-TS-3 (w/ RunningIndex)", "tabpfn", "running-index")

# Toto-2 appears only in the offset test, which is the one place the manuscript reports it.
TOTO2 = Row("Toto-2 (2.5b)", "toto2", "zero-shot")

CONTEMPORANEOUS_RUNS = TABLE_RUNS + (RUNNING_INDEX,)

# The distribution-shift variant sweeps only the models with a contemporaneous ability for the
# shift to break. At rho = 0 TS-ICL sits at 0.88 and Moirai-1 at 1.02, so neither reads the
# covariates to begin with and both would trace flat lines at the covariate-blind floor.
SHIFT_RUNS = tuple(row for row in TABLE_RUNS if row.model in ("tabpfn", "chronos2", "tirex2"))

# The lagged variant runs every reported configuration. Unlike the shift sweep, which omits the
# models that read nothing contemporaneously, a lag table is read down the column as well as along
# the row: a flat row at the floor is part of what it reports.
LAG_RUNS = (TABLE_RUNS[0], RUNNING_INDEX) + TABLE_RUNS[1:]

# The short lagged table, of earlier drafts, printed the configurations a lag changes: TabPFN's
# two, which fall to the floor at the first step, and Chronos-2 and TiRex-2, which decay with it.
# It is no longer in the manuscript, which prints all of them (Table 5, Appendix C), because "flat
# at the floor throughout" is better shown than asserted -- and one of those flat rows, TS-ICL, is
# the reason the fall cannot be explained by same-row regression alone.
LAG_TABLE_RUNS = (TABLE_RUNS[0], RUNNING_INDEX, TABLE_RUNS[1], TABLE_RUNS[2])

# The offset test reports every model, in the order the manuscript's table lists them. Nothing is
# omitted here: a model at the floor on a pure copy at a known offset is the strongest form of the
# negative result, so the flat rows carry as much as the others.
OFFSET_RUNS = (TABLE_RUNS[1], TABLE_RUNS[0], RUNNING_INDEX, TABLE_RUNS[3], TABLE_RUNS[4],
               TABLE_RUNS[5], TOTO2, TABLE_RUNS[2])

class XmindArms(NamedTuple):
    """One model run three ways over the same instances."""
    observed: Row       # the covariate over the horizon too, as every other variant gives it
    withheld: Row       # the covariate only up to the forecast boundary
    univariate: Row     # no covariate at all: the denominator that says what the covariate bought


# X-mind preemption. Chronos-2 is reported with the covariate withheld over the horizon, since an
# observed structured covariate correlates with the target there and lets a model score without
# resolving the lag. TiRex-2 cannot be asked that way (see `xmind.past_only`) and is reported with
# the covariate observed; both arms are run for both models so that either choice can be checked.
XMIND_ARMS = {
    "chronos2": XmindArms(TABLE_RUNS[1],
                          Row("Chronos-2 (covariate withheld over the horizon)",
                              "chronos2", "past-only"),
                          Row("Chronos-2 (no covariate)", "chronos2", "univariate")),
    "tirex2": XmindArms(TABLE_RUNS[2],
                        Row("TiRex-2 (covariate withheld over the horizon)", "tirex2", "past-only"),
                        Row("TiRex-2 (no covariate)", "tirex2", "univariate")),
}
# (model, lag) for each sweep, each model at a lag it reads on the offset test
XMIND_SWEEPS = (("chronos2", 16), ("chronos2", 4), ("tirex2", 1))

XMIND_VIEW = {row.key: xmind.VIEWS[row.variant]
              for arms in XMIND_ARMS.values() for row in arms}


def view_for(row):
    """What a row is shown of an instance set. Every row but the X-mind controls sees all of it."""
    return XMIND_VIEW.get(row.key, xmind.known)


# TS-ICL's forecast mode cannot be given a future covariate one step long. The library represents
# dict covariates by squeezing each channel and stacking them into (C, T, 1); at a horizon of one
# the squeeze removes the time axis, so the tensor comes out rank 2 and the channel count would be
# read as the sequence length. Its validation rejects that rather than building it. The offset test
# is the only place TS-ICL meets a horizon of one, so the gap is declared here and the cell is
# printed empty rather than filled by wiring that row differently from its own other cells.
OFFSET_UNSUPPORTED = {("tsicl", "forecast"): (1,)}


def _offset_rows(delta):
    return tuple(row for row in OFFSET_RUNS
                 if delta not in OFFSET_UNSUPPORTED.get(row.key, ()))


# Which rows each case is scored on. A case names an instance set; the shift and lag cases are one
# per point of their sweep, so a sweep is an ordinary set of runs rather than a special mode.
CASES = {CONTEMPORANEOUS: CONTEMPORANEOUS_RUNS,
         **{name: SHIFT_RUNS for name in shift.CASES},
         **{name: LAG_RUNS for name in lag.CASES},
         **{offset.case(delta): _offset_rows(delta) for delta in offset.DELTAS},
         **{xmind.case(source, alpha, delta): tuple(XMIND_ARMS[model])
            for model, delta in XMIND_SWEEPS
            for source in xmind.SOURCES for alpha in xmind.ALPHAS}}

ALL_RUNS = tuple(dict.fromkeys(row for rows in CASES.values() for row in rows))

# Each sweep's cases in axis order, with its zero point reading the contemporaneous runs.
SHIFT_CASES = tuple(CONTEMPORANEOUS if scale <= 0 else shift.case(scale)
                    for scale in shift.SCALES)
LAG_CASES = tuple(CONTEMPORANEOUS if max_lag <= 0 else lag.case(max_lag)
                  for max_lag in lag.MAX_LAGS)
OFFSET_CASES = tuple(offset.CASES)
# one sweep over alpha per lag and source
XMIND_CASES = {(delta, source): tuple(xmind.case(source, alpha, delta) for alpha in xmind.ALPHAS)
               for delta in xmind.DELTAS for source in xmind.SOURCES}


def task_for(case):
    """Which results tree a case belongs to, and which protocol constants its manifest is held to."""
    if case in xmind.CASES:
        return xmind.TASK
    return OFFSET_TASK if case in offset.DELTA_OF else TASK


def build_instances(case):
    """The instance set a case names, built fresh.

    Building the shift cases costs a couple of seconds each -- the level-set projection is the
    expensive part -- which is cheap enough that they are rebuilt wherever they are needed rather
    than cached. Identity between a run and the table that scores it is established by the
    manifest's digest, not by a shared file.
    """
    if case == CONTEMPORANEOUS:
        return data.instances()
    if case in shift.SCALE_OF:
        return shift.instances(shift.SCALE_OF[case])
    if case in lag.LAG_OF:
        return lag.instances(lag.LAG_OF[case])
    if case in offset.DELTA_OF:
        return offset.instances(offset.DELTA_OF[case])
    if case in xmind.CASES:
        source, alpha, delta = xmind.CASES[case]
        return xmind.instances(source, alpha, delta=delta)
    raise ValueError(f"unknown case {case!r}; known: {', '.join(CASES)}")


# Moirai-1 draws sample paths from a stream seeded once per call and consumed in batch order, so
# both of these change the quantiles and both are recorded in the manifest.
MOIRAI_BATCH_SIZE = 8
MOIRAI_NUM_SAMPLES = 100

# Measured sensitivities, which is why the manifest records the batch size of the adapters that
# take one and the device of the adapters that take one (TabPFN places itself, so its device is
# not recorded):
#   TiRex-2   batch size changes its forecast (3e-3 relative between 1 and 128); input precision
#             does not. The reported runs used both, and its cells reproduce either way.
#   TabPFN    the device changes its forecast (8e-4 relative, CPU against GPU); input precision
#             changes it (1e-3, float32 against float64 covariates); batch size does not, exactly,
#             and neither does repetition.
#   Chronos-2 none of the three, to 1e-5.
# Two reported sweeps were produced two months apart and differ from this runner in different ways.
# The lagged sweep ran on the CPU: reproducing its call there matches its per-instance errors
# exactly, and this runner's GPU forecasts sit 8e-4 from them. The distribution-shift sweep ran on
# the GPU, from a float32 instance cache, one instance per call. Every published value reproduces
# either way, and every model here runs on the GPU rather than carrying a per-model device.


def row_for(model, variant):
    """The reported row a (model, variant) pair belongs to."""
    for row in ALL_RUNS:
        if row.key == (model, variant):
            return row
    raise ValueError(f"no reported row for {model!r} / {variant!r}; "
                     f"known: {', '.join(f'{r.model}/{r.variant}' for r in ALL_RUNS)}")


def jobs(model=None, case=None, variant=None):
    """The (row, case) pairs to run, optionally narrowed to one model, case or variant."""
    return tuple((row, name) for name, rows in CASES.items() for row in rows
                 if (model is None or row.model == model)
                 and (case is None or name == case)
                 and (variant is None or row.variant == variant))
