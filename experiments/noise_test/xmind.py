"""X-mind preemption: how much real structure it takes before a model stops reading the covariate.

The Noise Test denies the target's own history any story to tell, which is what isolates the
cross-variate reading. Real targets are not like that, and a model that has something plausible to
say from the history alone may say it instead of reading across channels. This variant measures
where that switch happens, on the construction where the covariate is least deniable.

Each instance is the offset test at a single lag, with the leading covariate blended:

    covariate = sqrt(1 - alpha) * noise + sqrt(alpha) * z(window)
    target    = covariate delayed by delta steps

The blend preserves unit variance, so alpha is the structured share of the covariate's variance,
and the window is a standardized stretch of a real recording. The relation is untouched at every
alpha -- the target is still an exact delayed copy, so a model that reads the covariate scores
zero throughout the sweep. Any rise in error is the model preferring the story the target's own
history now tells.

Each model is swept at a lag it reads on the offset test (protocol.XMIND_DELTAS), so the lag is
part of the case. The horizon is the lag as well.

The denominator is the model's own univariate forecast -- no covariate at all -- so 1 reads as "the
covariate bought nothing". The analytic alternative -- the error of a predictor that knows the
structured component perfectly and the noise not at all, sqrt(1 - alpha) times the mean absolute
deviation of a standard normal -- was measured and rejected: it assumes a perfect within-variate
extrapolator, which Chronos-2 is not, so a curve can sit within a few percent of that bound while
the covariate is still worth a third of the error. It also goes to zero as alpha goes to one.

The window is drawn before the noise, so an instance's structure is the same at every alpha and
the sweep is paired across its axis.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from utils.protocol import (OFFSET_CONTEXT, XMIND_ALPHAS, XMIND_DELTA, XMIND_DELTAS,
                            XMIND_INSTANCES, XMIND_REJECT_RATIO, XMIND_REJECT_WINDOW)
from experiments.noise_test import data, offset

TASK = "xmind"
TARGET, LEAD = offset.TARGET, offset.LEAD

SOURCES = ("delaware", "nvda")
LABELS = {"delaware": "Delaware @ Trenton", "nvda": "NVDA close"}
SHORT = {"delaware": "Delaware", "nvda": "NVDA"}       # row labels; the long names go in the legend
SERIES = {"delaware": "delaware_target", "nvda": "nvda"}

DATA = Path(__file__).resolve().parents[2] / "data" / "simpletimebench"

_loaded = {}


def series(source):
    """One real series, loaded once."""
    if source not in _loaded:
        if str(DATA) not in sys.path:
            sys.path.insert(0, str(DATA))
        import fetch
        _loaded[source] = fetch.load(SERIES[source]).to_numpy(dtype=np.float64)
    return _loaded[source]


def window(rng, source, length):
    """A standardized window of the real series, redrawn until it is not degenerate.

    `rng` is numpy's legacy generator, drawn from in a fixed order, so an instance's window is the
    same at every alpha of the sweep and the curve is paired across its own axis.
    """
    values = series(source)
    while True:
        start = rng.randint(len(values) - length)
        segment = values[start:start + length]
        spread = segment.std()
        if spread < 1e-9:
            continue
        standardized = (segment - segment.mean()) / spread
        rolling = pd.Series(standardized).rolling(XMIND_REJECT_WINDOW).std().to_numpy()
        if np.nanmin(rolling[XMIND_REJECT_WINDOW - 1:]) < XMIND_REJECT_RATIO:
            continue
        return standardized, start


def build(seed, alpha, source, delta=XMIND_DELTA, context=OFFSET_CONTEXT):
    """One instance: the blended covariate, and the target that copies it `delta` steps later."""
    rng = np.random.RandomState(int(seed))
    structure, _ = window(rng, source, context + delta)
    noise = rng.randn(context + delta)
    lead = np.sqrt(1.0 - alpha) * noise + np.sqrt(alpha) * structure

    target = np.empty_like(lead)
    target[delta:] = lead[:-delta]
    target[:delta] = target[delta]
    return pd.DataFrame({LEAD: lead.astype(np.float32), TARGET: target.astype(np.float32)})


def instances(source, alpha, seeds=range(XMIND_INSTANCES), delta=XMIND_DELTA,
              context=OFFSET_CONTEXT):
    """The instance set at one source and one alpha."""
    contexts, horizons, truth, context_targets = [], [], [], []
    for seed in seeds:
        frame = build(seed, alpha, source, delta, context)
        past, ahead = frame.iloc[:context], frame.iloc[context:]
        contexts.append(past)
        horizons.append(ahead)
        truth.append(ahead[TARGET].to_numpy(dtype=np.float64))
        context_targets.append(past[TARGET].to_numpy(dtype=np.float64))
    count = len(contexts)
    return data.Instances(contexts, horizons, np.asarray(truth), np.asarray(context_targets),
                          np.ones(count, dtype=int), [None] * count,
                          np.zeros(count), np.ones(count, dtype=bool),
                          target=TARGET, covariates=(LEAD,))


# --- what a row is shown of an instance ------------------------------------------------------
# The three rows of this sweep are three views of one instance set, not three constructions. Which
# view a row gets belongs to the row, so the instances -- and their digest -- stay shared.


def known(contexts, horizons, target):
    """Everything: the covariate is observed over the horizon, as in every other variant here."""
    return contexts, horizons


def past_only(contexts, horizons, target):
    """The covariate withheld over the horizon, which is how the reported sweep asks Chronos-2.

    The column stays and its values become NaN, so the adapter is handed the same frame either way.
    Chronos-2 forecasts identically from a NaN covariate and from an absent one -- measured on the
    offset test, to 0.00e+00. TiRex-2 cannot be asked this way: given it, TiRex-2 forecasts at its
    univariate forecast at every alpha, including alpha = 0, where it reads the same covariate when
    it continues over the horizon. It is reported with the covariate observed instead.
    """
    hidden = []
    for horizon in horizons:
        frame = horizon.copy()
        for column in frame.columns:
            if column != target:
                frame[column] = np.full(len(frame), np.nan, dtype=frame[column].dtype)
        hidden.append(frame)
    return contexts, hidden


def blind(contexts, horizons, target):
    """No covariate at all: the denominator that reads as what the covariate bought."""
    return ([context[[target]] for context in contexts],
            [horizon[[target]] for horizon in horizons])


VIEWS = {"zero-shot": known, "past-only": past_only, "univariate": blind}


def case(source, alpha, delta=XMIND_DELTA):
    """The results-directory name for one point of a sweep."""
    return f"xmind_d{delta}_{source}_a{alpha:.2f}"


ALPHAS = tuple(XMIND_ALPHAS)
DELTAS = tuple(XMIND_DELTAS)
CASES = {case(source, alpha, delta): (source, alpha, delta)
         for delta in DELTAS for source in SOURCES for alpha in ALPHAS}
