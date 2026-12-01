"""The oracle-context probe: nowcasting with the reference context reduced to a copy of the answer.

The reference context is the current window itself, row for row and channel for channel, so it
contains the target over exactly the steps the model has to produce. Retrieval is all that is left
to do, which makes this the easiest cross-variate task there is -- and therefore a clean way to show
what the NaN delimiter does. Without it the two blocks read as one continuous series and a model
carries the reference context straight across the seam; with it the same model recovers the target.

Two instances from different domains, so the effect does not rest on one dataset, each predicted at
both delimiter lengths by the three models the Noise Test shows to have a cross-variate ability.

Usage (from the repository root, in the model's environment):
    python -m experiments.nowcasting.oracle_probe --model chronos2
"""

import argparse

import numpy as np
import pandas as pd

from utils import metrics, models, protocol, results
from experiments.nowcasting import task

TASK = "oracle_probe"
PERIOD = 64                     # the window is both the reference context and the horizon
DELIMITERS = (0, 64)

DATA = results.REPO / "data" / "test"
CASES = {
    "revs": dict(csv=DATA / "revs" / "processed" / "20130810_01_01_01_grandsport_seg11.csv",
                 target="vyCG", start=None, freq="50ms", label="Revs"),
    "jena": dict(csv=DATA / "jena" / "processed" / "summer_2011.csv",
                 target="p", start=352, freq="10min", label="Jena"),
}

# The models with a cross-variate ability to exhibit; the probe says nothing about the others.
MODELS = {"chronos2": "zero-shot", "tsicl": "impute", "tirex2": "zero-shot"}


def instance(case, delimiter):
    """The oracle instance: reference context, current window, and the target's true values.

    reference  the window, every channel, followed by `delimiter` all-NaN rows
    current    the same window, every channel; the adapter withholds the target itself
    truth      the target over the window, which is also what the reference context contains
    """
    spec = CASES[case]
    frame = pd.read_csv(spec["csv"])
    start = len(frame) // 2 if spec["start"] is None else spec["start"]
    window = frame.iloc[start:start + PERIOD].reset_index(drop=True)
    return (task.with_delimiter(window, delimiter), window.copy(),
            window[spec["target"]].to_numpy(dtype=np.float64))


def adapter_arguments(model_name, variant, freq, device):
    """Constructor arguments for a model's adapter; only some of them take a timestamp axis."""
    if model_name == "chronos2":
        return {"checkpoint": None, "device": device, "freq": freq}
    if model_name == "tsicl":
        return {"mode": variant}
    return {"device": device}


def run(model_name, device="cuda", force=False):
    variant = MODELS[model_name]
    model = None

    for case, spec in CASES.items():
        for delimiter in DELIMITERS:
            directory = results.run_dir(case, model_name, variant, delimiter, task=TASK)
            keys = [(case, spec["target"])]
            if results.is_complete(directory, keys) and not force:
                print(f"already done: {directory.relative_to(results.REPO)}")
                continue

            reference, current, truth = instance(case, delimiter)
            if model is None:
                model = models.load(model_name,
                                    **adapter_arguments(model_name, variant, spec["freq"], device))
            if hasattr(model, "freq"):
                model.freq = spec["freq"]

            quantiles = model.predict([reference], [current], spec["target"])
            results.save_prediction(directory, case, spec["target"], quantiles)
            results.write_manifest(directory, case=case, model=model_name, variant=variant,
                                   delimiter=delimiter, task=TASK,
                                   native_levels=getattr(model, "native_levels", None),
                                   window_start=int(spec["start"] or len(pd.read_csv(spec["csv"])) // 2),
                                   recording=spec["csv"].name)

            median = quantiles[0, protocol.MEDIAN_INDEX, :]
            print(f"{case} L={delimiter}: relMAE "
                  f"{metrics.relmae(median, truth, reference[spec['target']].to_numpy()):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    run(arguments.model, arguments.device, arguments.force)


if __name__ == "__main__":
    main()
