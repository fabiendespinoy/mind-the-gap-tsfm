"""Model adapters, one per foundation model, behind a single prediction interface.

An adapter turns the nowcasting inputs into whatever its model's API expects and returns
quantiles on the cross-model grid:

    predict(references, currents, target) -> (n_windows, len(LEVELS), horizon)

`references` and `currents` are per-window DataFrames holding every channel; `target` is the
channel withheld over the current context. The adapter also declares `native_levels`: the levels
its model emits natively when those are a subset of the grid, so a run records whether any saved
quantile was interpolated.

Adapters are imported on demand. The models have incompatible dependencies and live in separate
environments, so importing this package must not import any of them.
"""

from importlib import import_module

ADAPTERS = {
    "chronos2": ("utils.models.chronos2", "Chronos2"),
    "tirex2": ("utils.models.tirex2", "TiRex2"),
    "tsicl": ("utils.models.tsicl", "TSICLModel"),
    "tabpfn": ("utils.models.tabpfn", "TabPFN"),
    "moirai1": ("utils.models.moirai1", "Moirai1"),
    "toto2": ("utils.models.toto2", "Toto2"),
}


def load(model, **kwargs):
    """Instantiate the adapter for `model`."""
    if model not in ADAPTERS:
        raise ValueError(f"unknown model {model!r}; known: {', '.join(ADAPTERS)}")
    module_name, class_name = ADAPTERS[model]
    return getattr(import_module(module_name), class_name)(**kwargs)
