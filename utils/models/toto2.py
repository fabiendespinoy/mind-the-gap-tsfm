"""Toto-2 adapter.

A native-multivariate forecaster with no notion of a covariate: every channel is forecast jointly
and the target's channel is read back out. That makes it the one adapter here that cannot be given
values over the horizon -- there is nowhere to put them, since the horizon is what it produces --
so the current context is used only for its length. The covariates still reach the model, over the
reference context, which is where the information the Noise Test asks about lives.

Its output head is a fixed nine-quantile regressor, so the saved grid is interpolated from those
nine and clamped outside their range, exactly as for TiRex-2.

The context is patched, so its length must be a multiple of PATCH; every case here satisfies that
and the adapter refuses rather than silently padding, which would put invented values in front of
the context a result is attributed to.
"""

import numpy as np

from ..protocol import LEVELS
from .quantiles import interpolate

OPEN_WEIGHTS = "Datadog/Toto-2.0-2.5B"
PATCH = 32
CHUNK = 32      # windows per call; bounds GPU memory


class Toto2:
    def __init__(self, checkpoint=None, device="cuda"):
        import torch
        from toto2 import Toto2Model

        self.torch = torch
        self.device = device
        self.levels = LEVELS.tolist()
        self.model = Toto2Model.from_pretrained(str(checkpoint) if checkpoint else OPEN_WEIGHTS)
        self.model = self.model.to(device).eval()
        self.native_levels = None       # filled from the first forecast, whose width names them

    def predict(self, references, currents, target):
        columns = [target] + [c for c in references[0].columns if c != target]
        horizon = len(currents[0])
        if len(references[0]) % PATCH:
            raise ValueError(f"Toto-2 patches the context in {PATCH}s, but it is "
                             f"{len(references[0])} long")

        out = []
        for start in range(0, len(references), CHUNK):
            block = references[start:start + CHUNK]
            values = np.stack([reference[columns].to_numpy(dtype=np.float32).T
                               for reference in block])          # (n, channels, context)
            series = self.torch.tensor(values, device=self.device)
            with self.torch.no_grad():
                quantiles = self.model.forecast(
                    {"target": series,
                     "target_mask": self.torch.ones_like(series, dtype=self.torch.bool),
                     # one group per window: the channels of an instance are forecast together,
                     # and instances never see each other
                     "series_ids": self.torch.zeros(len(block), len(columns),
                                                    dtype=self.torch.long, device=self.device)},
                    horizon=horizon, has_missing_values=False)
            # (n_native, n, channels, horizon); channel 0 is the target, by `columns` above
            native = np.asarray(quantiles[:, :, 0, :].float().cpu().numpy())
            if self.native_levels is None:
                self.native_levels = self._levels_for(native.shape[0])
            out += [interpolate(native[:, j, :], self.native_levels, self.levels)
                    for j in range(native.shape[1])]
        return np.stack(out)

    @staticmethod
    def _levels_for(width):
        """The head's quantile knots, which are evenly spaced and named only by their count."""
        if width != 9:
            raise ValueError(f"expected Toto-2's nine-quantile head, got {width} levels")
        return [round(0.1 * (i + 1), 2) for i in range(width)]
