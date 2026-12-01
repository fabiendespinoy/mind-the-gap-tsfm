"""Putting a model's native quantiles onto the shared grid.

Two of the adapters have a fixed nine-quantile head rather than a distribution to read levels
off, so eight of the other twelve levels of the saved grid are interpolated and the four that
fall outside the native range are clamped. Each adapter records its native levels in the manifest,
so a saved quantile can always be told from an interpolated one.
"""

import numpy as np


def interpolate(values, native, levels):
    """A (n_native, horizon) quantile array onto `levels`, clamping outside the native range."""
    native = np.asarray(native, dtype=float)
    rows = []
    for level in levels:
        if level <= native[0]:
            rows.append(values[0])
        elif level >= native[-1]:
            rows.append(values[-1])
        else:
            upper = int(np.searchsorted(native, level))
            weight = (level - native[upper - 1]) / (native[upper] - native[upper - 1])
            rows.append((1.0 - weight) * values[upper - 1] + weight * values[upper])
    return np.stack(rows)
