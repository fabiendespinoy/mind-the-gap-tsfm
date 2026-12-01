"""TiRex-2 adapter.

A native-multivariate, patch-based forecaster. The target is given for the reference context only
and the covariates span reference and current context together as known future covariates, so the
model nowcasts the target from the covariate values concurrent with it.

Its output head is a fixed nine-quantile regressor, so the saved grid is a linear interpolation of
those nine, clamped at the levels that fall outside their range. `native_levels` records which
levels were not interpolated.

The model's xLSTM kernels are compiled on demand, which needs a CUDA toolchain the environment
provides but does not expose; `prepare_build_environment` points the build at it, so no entry
point has to export anything.
"""

import glob
import os
import sys

import numpy as np

from ..protocol import LEVELS
from .quantiles import interpolate


def _prepend(variable, value):
    """Put `value` at the front of a colon-separated environment variable, once."""
    parts = [p for p in os.environ.get(variable, "").split(os.pathsep) if p]
    if value not in parts:
        os.environ[variable] = os.pathsep.join([value] + parts)


def prepare_build_environment():
    """Make the environment's CUDA toolchain visible to the extension build.

    The xLSTM kernels are compiled on first use and the extension is keyed by shape, so a build
    can be triggered at any point in a run rather than once at install time. The toolchain sits
    inside the environment that `sys.prefix` names, but three things are not found by default:
    nvcc's root (CUDA_HOME), the ninja binary (PATH), and the CUDA headers, which this environment
    keeps under `targets/<arch>/include` rather than `include` (CPATH) -- so nvcc finds them and
    the host compiler does not. CUDA_HOME is kept if already set; PATH and CPATH keep their entries,
    with the environment's directories put in front.
    """
    os.environ.setdefault("CUDA_HOME", sys.prefix)

    binaries = os.path.join(sys.prefix, "bin")
    if os.path.isdir(binaries):
        _prepend("PATH", binaries)

    candidates = [os.path.join(sys.prefix, "include"),
                  *glob.glob(os.path.join(sys.prefix, "targets", "*", "include"))]
    for directory in candidates:
        if os.path.exists(os.path.join(directory, "cuda_runtime_api.h")):
            _prepend("CPATH", directory)


class TiRex2:
    OPEN_WEIGHTS = "NX-AI/TiRex-2"

    def __init__(self, checkpoint=None, device="cuda", batch_size=128):
        prepare_build_environment()

        import torch
        from tirex2 import load_model

        self.torch = torch
        self.levels = LEVELS.tolist()
        self.batch_size = batch_size
        self.model = load_model(str(checkpoint) if checkpoint else self.OPEN_WEIGHTS,
                                device=device)
        self.native_levels = list(self.model._quantile_levels())

    def predict(self, references, currents, target):
        from tirex2 import TimeseriesType

        series = []
        for reference, current in zip(references, currents):
            covariates = [c for c in reference.columns if c != target]
            past = reference[target].to_numpy(dtype=np.float32)
            spanning = np.concatenate([reference[covariates].to_numpy(dtype=np.float32),
                                       current[covariates].to_numpy(dtype=np.float32)]).T
            series.append(TimeseriesType(
                target=self.torch.from_numpy(past).unsqueeze(0),
                past_covariates=None,
                future_covariates=self.torch.from_numpy(spanning),
            ))

        forecasts = self.model.forecast(series, len(currents[0]), output_type="numpy",
                                        batch_size=self.batch_size)
        # one (n_variates=1, n_native, horizon) array per window
        return np.stack([interpolate(f[0], self.native_levels, self.levels) for f in forecasts])
