"""Run one nowcasting configuration and write its predictions.

    python -m experiments.nowcasting.run --model chronos2 --variant zero-shot \
        --case jena_summer_summer --delimiter 64 --seed 42

One configuration is a model, a variant of it, a test case, a delimiter length and a retrieval
seed, and it writes one .npz per (recording, channel) plus a manifest. A configuration whose
manifest is already present is skipped unless --force is given, so a sweep can be resumed.

The samples come from `utils.sampling`, which draws from the global random streams; the model
call is wrapped so it cannot disturb them, and every model therefore sees the same samples.
"""

import argparse
from itertools import groupby
from pathlib import Path

from utils import datasets, models, protocol, results, sampling
from experiments.nowcasting import runs, task


def adapter_arguments(model, variant, case, delimiter, seed, device):
    """Constructor arguments for a model's adapter; `variant` means something different to each.

    `freq` goes only to the adapters whose model takes a timestamp axis; TiRex-2 and TS-ICL are
    handed plain arrays and have no notion of time.
    """
    if model == "chronos2":
        checkpoint = runs.CHECKPOINTS[variant]
        return {"checkpoint": results.REPO / checkpoint if checkpoint else None,
                "device": device, "freq": case.freq}
    if model == "tabpfn":
        return {"freq": case.freq}
    if model == "moirai1":
        return {"size": variant, "freq": case.freq,
                "batch_size": runs.moirai_batch_size(case.name, delimiter, seed)}
    if model == "tsicl":
        return {"mode": variant}
    return {"device": device}


def run(model_name, variant, case_name, delimiter, seed, device="cuda", force=False,
        root=None):
    case = datasets.load(case_name)
    directory = results.run_dir(case_name, model_name, variant, delimiter, seed, root)
    keys = datasets.prediction_keys(case)

    if results.is_complete(directory, keys) and not force:
        print(f"already done: {directory}")
        return directory

    arguments = adapter_arguments(model_name, variant, case, delimiter, seed, device)
    model = models.load(model_name, **arguments)

    for (stem, channel), group in groupby(sampling.iter_samples(case, seed),
                                          key=lambda s: (s.stem, s.channel)):
        windows = list(group)
        references = [task.with_delimiter(s.reference, delimiter) for s in windows]
        currents = [s.current for s in windows]

        with sampling.seed_guard():
            quantiles = model.predict(references, currents, channel)

        if quantiles.shape != (len(windows), len(protocol.LEVELS), protocol.CURRENT_CONTEXT):
            raise ValueError(f"{stem}/{channel}: adapter returned {quantiles.shape}")
        results.save_prediction(directory, stem, channel, quantiles)
        print(f"  {stem} / {channel}: {len(windows)} windows")

    results.write_manifest(
        directory, case=case_name, model=model_name, variant=variant,
        delimiter=delimiter, seed=seed,
        native_levels=getattr(model, "native_levels", None),
        batch_size=getattr(model, "batch_size", None),
        checkpoint=runs.CHECKPOINTS.get(variant) if model_name == "chronos2" else None,
    )
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=tuple(models.ADAPTERS))
    parser.add_argument("--variant", required=True,
                        help="chronos2: zero-shot | cpt-targeted | cpt-targeted-distill; "
                             "tsicl: forecast | impute; moirai1: large; otherwise zero-shot")
    parser.add_argument("--case", required=True, choices=tuple(datasets.TEST_CASES))
    parser.add_argument("--delimiter", type=int, default=protocol.DELIMITER)
    parser.add_argument("--seed", type=int, default=protocol.SEED)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true", help="rerun even if already complete")
    parser.add_argument("--results-root", type=Path, default=None,
                        help="write somewhere other than results/ (for verification runs)")
    args = parser.parse_args()

    directory = run(args.model, args.variant, args.case, args.delimiter, args.seed,
                    args.device, args.force, args.results_root)
    print(f"\n{directory}")


if __name__ == "__main__":
    main()
