"""The offset variant: one leading covariate, and a horizon exactly as long as the lag.

The covariate is white noise and the target is that same noise delayed by delta steps, so the two
channels carry one relation and nothing else. What makes this variant different from the lagged one
is the horizon: it is delta steps long, which places every value the horizon target needs inside
the context. The model is not asked to infer a relation from covariates observed alongside the
horizon; it is asked to carry a value it has already seen across the forecast boundary. That is the
weakest form of the question -- a pure copy at a known offset -- so a model at the floor here has no
reading of a lagged relation at all, not merely a weak one.

Delaying leaves the first delta steps of the target without a source. They are held at the target's
first defined value, which touches only the beginning of the context and never the horizon.

The covariate is supplied over the horizon as well, as it is to every model in every other variant.
It carries no information there -- those values are independent noise, and the answer lies in the
context -- so this costs the test nothing, while wiring one variant differently from the rest would
mean each row's number could not be compared with that model's own numbers elsewhere.
"""

import numpy as np
import pandas as pd

from utils.protocol import OFFSET_CONTEXT, OFFSET_DELTAS, OFFSET_INSTANCES
from experiments.noise_test import data

TASK = "offset_test"
TARGET = "Target"
LEAD = "Lead"
COLUMNS = [LEAD, TARGET]


def build(seed, delta, context=OFFSET_CONTEXT):
    """One instance, as a single frame spanning the context and the horizon.

    The generator is numpy's legacy `RandomState`, not `default_rng` as the other variants use.
    That is protocol rather than preference: it is what the reported instances were drawn with, and
    the two produce different streams from the same seed.
    """
    length = context + delta
    lead = np.random.RandomState(seed).randn(length).astype(np.float32)
    target = np.empty(length, dtype=np.float32)
    target[delta:] = lead[:length - delta]
    target[:delta] = target[delta]
    return pd.DataFrame({LEAD: lead, TARGET: target})


def instances(delta, seeds=range(OFFSET_INSTANCES), context=OFFSET_CONTEXT):
    """The instance set at one offset.

    Every instance is admitted and the relation is the same for all of them, so there is no
    retention mask and no relation to record: `sources` is one everywhere, and the digest rests on
    the covariate channel alone.
    """
    contexts, horizons, truth, context_targets = [], [], [], []
    for seed in seeds:
        frame = build(seed, delta, context)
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


def case(delta):
    """The results-directory name for one offset."""
    return f"offset{delta}"


DELTAS = tuple(OFFSET_DELTAS)
CASES = tuple(case(delta) for delta in DELTAS)
# Unlike the shift and lag sweeps, no point of this one reuses another variant's runs: at delta = 0
# the target would equal the covariate and the horizon would be empty.
DELTA_OF = dict(zip(CASES, DELTAS))
