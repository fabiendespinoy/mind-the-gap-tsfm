"""Noise Test instances: independent noise covariates and a target that is a fixed map of them.

One instance is built from its seed alone, in three steps:

    covariates   NOISE_COVARIATES independent i.i.d. Gaussian channels over the whole span,
                 min-max normalised to [0, 1] per channel
    relation     a dependency DAG with a single derived channel, drawn from `utils.dag`: a random
                 subset of the covariates, a random transform, random parameters
    target       that channel, appended as `Target`

The target is therefore stationary noise with no temporal structure of its own, and is fully
determined by the covariates at every step. The best a model can do without reading the covariates
is a constant at the context median, and the best it can do by reading them is exact -- which is
what makes a score between the two attributable to cross-variate inference alone.

`max_lag` selects between the two variants that share this construction: 0 gives contemporaneous
relations, where the target at each step depends on the covariates at that step, and a positive
value gives the lagged variant, where each source link is delayed by 1 to `max_lag` steps. Lagging
leaves the first steps of a source without a defined predecessor; `utils.dag` back-fills those with
the source's first value, which touches only the beginning of the context and never the horizon.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils import dag as dag_module
from utils.protocol import (NOISE_CONTEXT, NOISE_COVARIATES, NOISE_HORIZON, NOISE_INSTANCES,
                            NOISE_LAG_PROBABILITY)

TARGET = "Target"
COLUMNS = [f"Channel {i + 1}" for i in range(NOISE_COVARIATES)] + [TARGET]
SPAN = NOISE_CONTEXT + NOISE_HORIZON


def covariates(rng, length=SPAN, width=NOISE_COVARIATES):
    """Independent noise channels, min-max normalised to [0, 1] over the whole span.

    Normalising over context and horizon together rather than over the context alone is what keeps
    the covariates stationary across the two: a model that anchors on context statistics is not
    penalised for it, so a poor score cannot be blamed on a distributional seam. Displacing the
    horizon deliberately is the subject of the distribution-shift variant.
    """
    channels = rng.standard_normal((length, width)).astype(np.float32)
    low = channels.min(axis=0, keepdims=True)
    high = channels.max(axis=0, keepdims=True)
    spread = np.where(high - low < 1e-8, 1.0, high - low)
    return (channels - low) / spread


def draw(seed, max_lag=0):
    """The covariate channels of one instance, its relation, and the generator left mid-stream.

    The covariates are handed back before the target is derived from them, and the generator before
    it is exhausted, because the distribution-shift variant needs both: it displaces the covariates
    and draws the sign of that displacement from this same stream. Continuing from here is what
    makes its instances identical to these up to the point where they diverge.
    """
    rng = np.random.default_rng(seed)
    base = covariates(rng)
    dag = dag_module.generate_dag(NOISE_COVARIATES, NOISE_COVARIATES + 1, rng,
                                  use_lags=max_lag > 0,
                                  lag_probability=NOISE_LAG_PROBABILITY,
                                  # read only when the lags are on; the fallback keeps the draw
                                  # range valid for the contemporaneous case
                                  max_lag=max_lag or 1)
    return base, dag, rng


def frame(base, dag):
    """The covariate channels with the target derived from them, named."""
    return pd.DataFrame(dag_module.apply_dag(base, dag), columns=COLUMNS)


def build(seed, max_lag=0):
    """The channels of one instance, its DAG, and the generator left mid-stream."""
    base, dag, rng = draw(seed, max_lag)
    return frame(base, dag), dag, rng


def instance(seed, max_lag=0):
    """One instance split into the two blocks a model is shown.

    context  NOISE_CONTEXT rows, every channel including the target
    horizon  NOISE_HORIZON rows, every channel; the adapter withholds the target itself
    """
    data, dag, _ = build(seed, max_lag)
    return data.iloc[:NOISE_CONTEXT], data.iloc[NOISE_CONTEXT:], dag


@dataclass(frozen=True)
class Instances:
    """The instance set a run is scored on, built once and handed to every model.

    contexts / horizons  the two blocks per instance, as the adapters take them
    truth                the target over the horizon, (n, NOISE_HORIZON)
    context_targets      the target over the context, (n, NOISE_CONTEXT), the floor's input
    sources              how many covariates each target depends on; the distribution-shift
                         variant admits only the instances with at least two
    dags                 the relation drawn for each instance
    """

    contexts: list
    horizons: list
    truth: np.ndarray
    context_targets: np.ndarray
    sources: np.ndarray
    dags: list
    # per instance, how far the distribution-shift construction's level-set projection converged,
    # as a fraction of the context target range; zero where no displacement was applied
    residuals: np.ndarray = None
    # which instances the case scores on. Retention is a property of the construction, not of the
    # data: the contemporaneous test scores every instance, while the distribution shift can only
    # admit those whose target has more than one source. Runs predict the whole set either way, so
    # the mask stays a scoring decision and the stored predictions are indexed by seed throughout.
    retained: np.ndarray = None
    # the target column, and the covariate columns the digest covers. Both default to this
    # construction's; the offset variant builds its own two-channel instances and names them.
    target: str = TARGET
    covariates: tuple = None

    def __len__(self):
        return len(self.contexts)

    @property
    def fingerprint(self):
        """A digest of the set, recorded in every run's manifest.

        The claim that all models are scored on identical instances is otherwise an intention held
        up by a comment. With a digest it is checkable: the rows of one table must agree on it,
        whatever environment or month produced them, and a protocol constant that changed between
        two runs surfaces as a mismatch rather than as a number nobody can account for.

        It covers the covariate channels and the relation, which together determine an instance,
        and not the target channel those imply. The target is computed through the transform
        library, whose transcendental functions resolve differently on different builds: between
        numpy 1.26 and 2.x the targets here move by up to one unit in the last place, on 45 of the
        100 instances, while the covariates and every drawn parameter stay bit-identical. Hashing
        the target would report a library difference as a difference in the data.
        """
        digest = hashlib.sha256()
        for context, horizon, dag in zip(self.contexts, self.horizons, self.dags):
            for frame in (context, horizon):
                covariates = (frame.to_numpy(dtype=np.float64)[:, :NOISE_COVARIATES]
                              if self.covariates is None
                              else frame[list(self.covariates)].to_numpy(dtype=np.float64))
                digest.update(np.ascontiguousarray(covariates).tobytes())
            if dag is not None:     # a variant whose relation is fixed carries none
                digest.update(json.dumps(dag_module.dag_to_dict(dag, NOISE_COVARIATES),
                                         sort_keys=True).encode())
        return digest.hexdigest()


def collect(frames, dags, residuals=None, retained=None):
    """Assemble an instance set from full-span frames and the relations behind them.

    Kept separate from `instances` so that the variants which build their frames differently --
    the distribution shift displaces the horizon after the fact -- produce the same object and are
    scored by the same code.
    """
    contexts, horizons, truth, context_targets, sources = [], [], [], [], []
    for data, dag in zip(frames, dags):
        context, horizon = data.iloc[:NOISE_CONTEXT], data.iloc[NOISE_CONTEXT:]
        contexts.append(context)
        horizons.append(horizon)
        truth.append(horizon[TARGET].to_numpy(dtype=np.float64))
        context_targets.append(context[TARGET].to_numpy(dtype=np.float64))
        sources.append(len(dag[0][0]))
    return Instances(contexts, horizons, np.asarray(truth), np.asarray(context_targets),
                     np.asarray(sources), list(dags),
                     np.zeros(len(contexts)) if residuals is None else np.asarray(residuals),
                     np.ones(len(contexts), dtype=bool) if retained is None
                     else np.asarray(retained))


def instances(seeds=range(NOISE_INSTANCES), max_lag=0):
    """Build the whole instance set.

    Built once per run rather than once per model, so the comparison rests on identical instances
    by construction rather than on five copies of a generator agreeing.
    """
    frames, dags = [], []
    for seed in seeds:
        data, dag, _ = build(seed, max_lag)
        frames.append(data)
        dags.append(dag)
    return collect(frames, dags)
