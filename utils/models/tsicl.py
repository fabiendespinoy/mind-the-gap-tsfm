"""TS-ICL adapter, in either of the two ways the model can be asked a nowcasting question.

forecast  the covariates over the current context are passed as future covariates, the direct
          analogue of what the other models are given.
impute    the target is NaN over the current context while the covariates are fully observed, and
          the reconstruction of that stretch is read back as the nowcast.

Neither is allowed to auto-complete the NaN delimiter: it is masked out of the context rather than
filled in, so the delimiter stays a gap rather than becoming invented data.

`forecast` cannot be given future covariates a single step long. The library represents them by
squeezing each channel and stacking the result into (C, T, 1), and at a horizon of one the squeeze
takes the time axis with it, so the tensor comes out rank 2 with the channel count in the place of
the sequence length; its validation rejects the input rather than building that. `impute` is
unaffected, passing a dense (n, T, C) array through a different path. Nothing in the nowcasting
task reaches a horizon of one, and the one variant TS-ICL runs on that does, the offset test,
declares the gap rather than working
around it -- see `runs.OFFSET_UNSUPPORTED`.
"""

import types

import numpy as np

from ..protocol import LEVELS

FORECAST_CHUNK = 64     # windows per call; result-identical, bounds memory
IMPUTE_CHUNK = 8        # impute attends over reference and current context together, so it is heavier


def _patched_quantile_indices(self, quantile_levels):
    """Float-tolerant replacement for TSICL._get_quantile_indices.

    The stock method multiplies each level by 100 and matches it exactly against the training
    grid, which rejects 0.55 because 0.55 * 100 is 55.00000000000001. This matches to the nearest
    training level within a tolerance instead, and is otherwise identical: every level the stock
    method accepts resolves to the same index at distance zero.
    """
    forecaster = self.forecaster.tf_icl
    training = np.linspace(forecaster.start_quantile * 100, forecaster.end_quantile * 100,
                           forecaster.nb_quantiles)
    self.training_quantile_levels = training.tolist()
    indices = []
    for level in quantile_levels:
        nearest = int(np.argmin(np.abs(training - 100.0 * level)))
        if abs(training[nearest] - 100.0 * level) > 1e-6:
            raise ValueError(f"quantile level {level} is not on the TS-ICL output grid")
        indices.append(nearest)
    return indices


def _to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class TSICLModel:
    native_levels = None        # every level of the grid is a native TS-ICL quantile

    def __init__(self, mode="forecast"):
        from tsicl import TSICL

        if mode not in ("forecast", "impute"):
            raise ValueError(f"mode must be 'forecast' or 'impute', got {mode!r}")
        self.mode = mode
        self.levels = LEVELS.tolist()
        self.model = TSICL()
        self.model._get_quantile_indices = types.MethodType(_patched_quantile_indices, self.model)

    def predict(self, references, currents, target):
        horizon = len(currents[0])
        covariates = [c for c in references[0].columns if c != target]
        if self.mode == "forecast":
            return self._forecast(references, currents, target, covariates, horizon)
        return self._impute(references, currents, target, covariates, horizon)

    def _call(self, method, **kwargs):
        _, quantiles = method(quantile_levels=self.levels, point_estimator="median",
                              denormalize=True, squeeze_output=False,
                              allow_auto_complete=False, **kwargs)
        return _to_numpy(quantiles)

    def _forecast(self, references, currents, target, covariates, horizon):
        items = [{
            "target": reference[target].to_numpy(dtype=np.float32),
            "past_covariates": {c: reference[c].to_numpy(dtype=np.float32) for c in covariates},
            "future_covariates": {c: current[c].to_numpy(dtype=np.float32) for c in covariates},
        } for reference, current in zip(references, currents)]

        out = []
        for start in range(0, len(items), FORECAST_CHUNK):
            quantiles = self._call(self.model.forecast,
                                   inputs=items[start:start + FORECAST_CHUNK],
                                   prediction_length=horizon)
            out.append(np.transpose(quantiles[:, 0, :, :], (0, 2, 1)))
        return np.concatenate(out)

    def _impute(self, references, currents, target, covariates, horizon):
        targets = np.stack([
            np.concatenate([reference[target].to_numpy(dtype=np.float32),
                            np.full(horizon, np.nan, dtype=np.float32)])
            for reference in references])
        spanning = np.stack([
            np.concatenate([reference[covariates].to_numpy(dtype=np.float32),
                            current[covariates].to_numpy(dtype=np.float32)])
            for reference, current in zip(references, currents)])

        out = []
        for start in range(0, len(targets), IMPUTE_CHUNK):
            stop = start + IMPUTE_CHUNK
            quantiles = self._call(self.model.impute, inputs=targets[start:stop],
                                   covars=spanning[start:stop])
            out.append(np.transpose(quantiles[:, 0, -horizon:, :], (0, 2, 1)))
        return np.concatenate(out)
