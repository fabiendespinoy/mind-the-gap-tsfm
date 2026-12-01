"""Chronos-2 adapter.

The reference context is the series history and the current context is passed as the future,
with the target column removed: the model sees every covariate over the window it must predict,
and nothing of the target there. Windows are batched into one call per (recording, channel) by
giving each its own series id.

The quantile grid is Chronos-2's own 21 training levels, so `predict_df` takes its exact-index
path and no interpolation happens.

The timestamp axis is one unbroken grid at the test case's sampling interval: `predict_df` checks
that the future continues the context, and the forecast is invariant to the axis in any case.
"""

import numpy as np
import pandas as pd

from ..protocol import EPOCH, LEVELS

OPEN_WEIGHTS = "amazon/chronos-2"


class Chronos2:
    native_levels = None        # every level of the grid is native

    def __init__(self, checkpoint=None, device="cuda", freq=None):
        from chronos import BaseChronosPipeline

        self.freq = freq
        self.levels = LEVELS.tolist()
        self.columns = [str(level) for level in self.levels]    # predict_df names them str(level)
        self.pipeline = BaseChronosPipeline.from_pretrained(
            str(checkpoint) if checkpoint else OPEN_WEIGHTS, device_map=device)

    def predict(self, references, currents, target):
        history, future = [], []
        for series_id, (reference, current) in enumerate(zip(references, currents)):
            stamps = pd.date_range(EPOCH, periods=len(reference) + len(current),
                                   freq=self.freq)
            past = reference.copy()
            past["id"] = series_id
            past["timestamp"] = stamps[:len(reference)]

            ahead = current.copy()
            ahead["id"] = series_id
            ahead["timestamp"] = stamps[len(reference):]

            history.append(past)
            future.append(ahead.drop(columns=[target]))

        forecast = self.pipeline.predict_df(
            pd.concat(history, ignore_index=True),
            future_df=pd.concat(future, ignore_index=True),
            prediction_length=len(currents[0]),
            quantile_levels=self.levels,
            id_column="id",
            timestamp_column="timestamp",
            target=target,
        )
        # one group per window, rows in horizon order -> (n_windows, n_levels, horizon)
        return np.stack([group[self.columns].to_numpy().T
                         for _, group in forecast.groupby("id", sort=True)])
