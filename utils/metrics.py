"""The metrics and their aggregation.

Every metric here is a ratio against the same covariate-blind baseline: a statistic of the target's
history as the model itself was shown it. A value of 1 means the model did no better than ignoring
the covariates, below 1 that it read them, above 1 that it was actively misled. `relmae` is the
single-prediction form, shared by every task; `score` is the nowcasting form, which adds the
quantile metric and works per window.

    relMAE = (MAE(median forecast, truth) + EPS) / (MAE(context median, truth) + EPS)
    relWQL = (WQL(forecast quantiles, truth) + EPS) / (WQL(context quantiles, truth) + EPS)

with QL_q = 2[q(y - y_q)_+ + (1-q)(y_q - y)_+], averaged over levels and over the horizon.

Aggregation is a geometric mean applied in stages — windows, then recording, then channel, then
case — so every channel carries the same weight whatever number of recordings or windows happens
to represent it. Values are comparable within a case, not across cases: the strength of the
baseline varies with how much level information the reference context carries.
"""

import numpy as np
import pandas as pd

from .protocol import EPS, LEVELS, MEDIAN_INDEX, MEDIAN_MASK, NATIVE9_MASK

_LEVELS_3D = LEVELS[None, :, None]


def gmean(values):
    return float(np.exp(np.log(values).mean()))


def relmae(median, truth, context_target):
    """relMAE for one prediction: horizon MAE over the covariate-blind floor's horizon MAE.

    The floor is a constant at the median of the target as the model was shown it. Computed with
    `nanmedian` because some tasks blank part of that stretch -- the nowcasting reference context
    carries the NaN delimiter -- and the two agree wherever nothing is blanked.

    Accepts one prediction of shape (horizon,) or a stack of shape (n, horizon), with
    `context_target` shaped to match, and returns a float or an array of n accordingly.
    """
    median = np.asarray(median, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    context_target = np.asarray(context_target, dtype=np.float64)
    floor = np.nanmedian(context_target, axis=-1)
    error = np.mean(np.abs(median - truth), axis=-1)
    baseline = np.mean(np.abs(floor[..., None] - truth), axis=-1)
    ratio = (error + EPS) / (baseline + EPS)
    return float(ratio) if ratio.ndim == 0 else ratio


def wql(predicted, truth, mask=None):
    """Weighted quantile loss per window.

    predicted  (n, n_levels, horizon), or (n, n_levels) for a prediction held constant over the
               horizon, as the baseline's context quantiles are
    truth      (n, horizon)
    mask       selects a subset of LEVELS; None uses all of them
    """
    if predicted.ndim == 2:
        predicted = predicted[:, :, None]
    residual = truth[:, None, :] - predicted
    loss = 2.0 * (_LEVELS_3D * np.maximum(residual, 0.0)
                  + (1.0 - _LEVELS_3D) * np.maximum(-residual, 0.0))
    if mask is not None:
        loss = loss[:, mask, :]
    return loss.mean(axis=(1, 2))


def score(baselines, predictions, level_mask=NATIVE9_MASK):
    """Per-window metrics for one run -> long DataFrame.

    baselines    {(stem, channel): (truth, context_median, context_quantiles)}, from
                 `sampling.baselines`
    predictions  {(stem, channel): (n, n_levels, horizon)} on the LEVELS grid

    `relwql_median` restricts both sides of relWQL to the median level, where it must reproduce
    relMAE exactly: QL at 0.5 is the absolute error, and the context's 0.5 empirical quantile is
    its median. It is carried as a self-check on the two metrics agreeing where they overlap.
    """
    rows = []
    for key, (truth, context_median, context_quantiles) in baselines.items():
        quantiles = np.asarray(predictions[key], dtype=np.float64)
        median = quantiles[:, MEDIAN_INDEX, :]
        if median.shape != truth.shape:
            raise ValueError(f"{key}: prediction is {median.shape}, truth is {truth.shape}")

        stem, channel = key
        baseline_mae = np.mean(np.abs(context_median[:, None] - truth), axis=1)
        rows.append(pd.DataFrame({
            "file": stem,
            "channel": channel,
            "relmae": (np.mean(np.abs(median - truth), axis=1) + EPS) / (baseline_mae + EPS),
            "relwql": ((wql(quantiles, truth, level_mask) + EPS)
                       / (wql(context_quantiles, truth, level_mask) + EPS)),
            "relwql_median": ((wql(quantiles, truth, MEDIAN_MASK) + EPS)
                              / (wql(context_quantiles, truth, MEDIAN_MASK) + EPS)),
        }))
    return pd.concat(rows, ignore_index=True)


def aggregate(long, metric, exclude_channel=None):
    """windows -> recording -> channel -> case, a geometric mean at each stage."""
    per_file = long.groupby(["channel", "file"])[metric].apply(gmean)
    per_channel = per_file.groupby("channel").apply(gmean)
    if exclude_channel is not None:
        per_channel = per_channel[per_channel.index != exclude_channel]
    return gmean(per_channel)
