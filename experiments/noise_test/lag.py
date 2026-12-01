"""The lagged variant: the relation holds across time rather than within a step.

Every source link of the relation is delayed, by a lag drawn uniformly from 1 to `max_lag`, so the
target at a step is determined by the covariates at earlier steps instead of at that one. The
seeds, the covariate channels, the source subsets, the transform library and the horizon stay the
same; the lag draws come before the transform is picked, so an instance's transform and its
parameters are drawn afresh. The sweep over `max_lag` therefore varies one thing by design -- how
far back a model must reach -- against a contemporaneous baseline that is the previous variant
exactly.

This is a harder question than it looks. The covariates are known over the horizon, so the
information is present in the input either way; what a lag removes is the alignment. A model that
regresses the target on the covariates of the same row can read a contemporaneous relation and
cannot read a lagged one, however wide its context, because the two are in different rows. A model
that attends across the time axis can in principle read both.

Lagging leaves the first `lag` steps of a source without a predecessor. `utils.dag` back-fills them
with the source's first value rather than a NaN, which would propagate into the target and out
through the whole channel. That fill touches at most the first `max_lag` steps of the context and
never the horizon, so it cannot affect what is scored.
"""

from utils.protocol import NOISE_INSTANCES, NOISE_LAG_MAX
from experiments.noise_test import data


def case(max_lag):
    """The results-directory name for one lag bound."""
    return f"lag{max_lag}"


def instances(max_lag, seeds=range(NOISE_INSTANCES)):
    """The instance set at one lag bound.

    Unlike the distribution shift, this variant needs no construction of its own: a lag is drawn
    with the relation, so `data` builds these instances directly and every instance is admitted.
    """
    return data.instances(seeds, max_lag=max_lag)


def realized_lags(instances):
    """The lags actually drawn across an instance set, as (mean, max).

    The sweep's axis is the *bound* on the draw, which overstates how far back the relation reaches:
    at a bound of 64 the mean lag is about 34. The manuscript reports both, so the axis is not read
    as a distance.
    """
    drawn = [lag for dag in instances.dags for lag in dag[0][1]]
    return sum(drawn) / len(drawn), max(drawn)


MAX_LAGS = tuple(NOISE_LAG_MAX)
# A bound of zero draws no lag at all, so that point of the sweep *is* the contemporaneous instance
# set. It gets no case of its own: the sweep reads the contemporaneous runs, which also makes the
# column that anchors the table identical to the reported contemporaneous cells rather than merely
# equal to them.
LAGGED = tuple(max_lag for max_lag in MAX_LAGS if max_lag > 0)
CASES = tuple(case(max_lag) for max_lag in LAGGED)
LAG_OF = dict(zip(CASES, LAGGED))
