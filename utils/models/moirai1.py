"""Moirai-1 adapter.

The target is given over the reference context only and the covariates span reference and current
context together as `feat_dynamic_real`, the model's known-future channel. Moirai is a sampling
model, so the quantiles are read off `num_samples` sample paths; the sampler is seeded before every
call, so a run reproduces exactly.

The gluonts predictor is fixed to one context and covariate width at construction, so it is built
on the first prediction, when those are known, and reused.

`batch_size` is part of the protocol rather than a performance knob: the sampler is seeded once per
call and consumes its stream in batch order, so two batch sizes give two different sets of sample
paths. The runners record it in the manifest; for the legacy nowcasting runs whose manifests lack
it, `experiments/nowcasting/runs.MOIRAI_BATCH_SIZE` holds the recovered value.
"""

import warnings

import numpy as np
import pandas as pd

from ..protocol import EPOCH, LEVELS

NUM_SAMPLES = 500       # sample paths; enough to keep the 0.01 and 0.99 tails stable
SAMPLING_SEED = 0       # torch seed set before every call, so sampling is reproducible


class Moirai1:
    native_levels = None        # quantiles are taken from sample paths, so all levels are alike

    def __init__(self, size="large", freq=None, batch_size=4, num_samples=NUM_SAMPLES):
        import torch
        from uni2ts.model.moirai import MoiraiModule

        self.torch = torch
        self.freq = freq
        self.levels = LEVELS.tolist()
        self.batch_size = batch_size
        # like batch_size, part of the protocol rather than a knob: the quantiles are read off this
        # many paths, so the Noise Test runner records it; nowcasting uses the default
        self.num_samples = num_samples
        self.module = MoiraiModule.from_pretrained(f"Salesforce/moirai-1.1-R-{size}")
        self._predictor = None
        self._shape = None

    def _predictor_for(self, context_length, horizon, n_covariates):
        from uni2ts.model.moirai import MoiraiForecast

        shape = (context_length, horizon, n_covariates, self.batch_size, self.num_samples)
        if self._predictor is None or self._shape != shape:
            forecast = MoiraiForecast(
                module=self.module, patch_size="auto", num_samples=self.num_samples,
                prediction_length=horizon, context_length=context_length, target_dim=1,
                feat_dynamic_real_dim=n_covariates, past_feat_dynamic_real_dim=0)
            self._predictor = forecast.create_predictor(batch_size=self.batch_size)
            self._shape = shape
        return self._predictor

    def predict(self, references, currents, target):
        covariates = [c for c in references[0].columns if c != target]
        items = []
        for item_id, (reference, current) in enumerate(zip(references, currents)):
            spanning = np.concatenate([reference[covariates].to_numpy(dtype=np.float32),
                                       current[covariates].to_numpy(dtype=np.float32)]).T
            items.append({
                "start": pd.Period(EPOCH, freq=self.freq),
                "target": reference[target].to_numpy(dtype=np.float32),
                "feat_dynamic_real": spanning,
                "observed_feat_dynamic_real": ~np.isnan(spanning),
                "item_id": str(item_id),
            })

        predictor = self._predictor_for(len(references[0]), len(currents[0]), len(covariates))
        self.torch.manual_seed(SAMPLING_SEED)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="gluonts")
            forecasts = list(predictor.predict(items))

        by_id = {f.item_id: np.quantile(f.samples, self.levels, axis=0) for f in forecasts}
        return np.stack([by_id[str(i)] for i in range(len(items))])
