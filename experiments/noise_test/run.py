"""Run one Noise Test configuration and write its predictions.

    python -m experiments.noise_test.run --model chronos2

A configuration is a model, a variant of it, and a case naming the instance set. It writes one .npz
holding every instance's quantiles, plus a manifest carrying the digest of the instances it scored
-- which is what makes "all models saw the same instances" checkable rather than intended. A
configuration whose manifest is already present is skipped unless --force is given.

With --case and --variant omitted, every job the registry lists for the model is run in turn, so
one invocation per environment covers that environment's work: the contemporaneous test and, for
the models that take part in them, each point of the distribution-shift and lagged sweeps, the
offset test and the X-mind sweeps.
"""

import argparse
from pathlib import Path

from utils import metrics, models, protocol, results
from experiments.noise_test import runs


def adapter_arguments(model, variant, device="cuda", freq=protocol.NOISE_FREQ):
    """Constructor arguments for a model's adapter; `variant` means something different to each.

    `freq` goes only to the adapters whose model takes a timestamp axis. These channels carry no
    calendar, so the axis is a bare regular grid at whatever interval the variant records; it is
    inert for every model here, and is passed so that a run states what it used.
    """
    if model == "chronos2":
        return {"checkpoint": None, "device": device, "freq": freq}
    if model == "tabpfn":
        # "zero-shot" is the stock model with no derived features; any other variant names the
        # feature generator it switches on, which is how the lagged table's RunningIndex row and
        # its plain row stay one adapter with one difference between them
        return {"freq": freq,
                "features": () if variant == "zero-shot" else (variant,)}
    if model == "moirai1":
        return {"size": variant, "freq": freq,
                "batch_size": runs.MOIRAI_BATCH_SIZE,
                "num_samples": runs.MOIRAI_NUM_SAMPLES}
    if model == "tsicl":
        return {"mode": variant}
    return {"device": device}


def frequency(case):
    """The timestamp interval a case's instances are laid out on."""
    return protocol.OFFSET_FREQ if runs.task_for(case) == runs.OFFSET_TASK else protocol.NOISE_FREQ


def run(model_name, variant, case=runs.CONTEMPORANEOUS, device="cuda", force=False,
        root=None, loader=None):
    """Score one configuration. `loader` supplies the model, so several cases can share one."""
    row = runs.row_for(model_name, variant)
    task = runs.task_for(case)
    directory = results.run_dir(case, model_name, variant, task=task, root=root)
    instances = runs.build_instances(case)
    target = instances.target
    keys = [(case, target)]

    if results.is_complete(directory, keys) and not force:
        print(f"already done: {directory}")
        return directory

    arguments = adapter_arguments(model_name, variant, device, frequency(case))
    model = loader() if loader else models.load(model_name, **arguments)

    # a row may be shown less of an instance than it holds -- the X-mind sweep runs one model over
    # one instance set three ways -- so what reaches the adapter goes through the row's view
    contexts, horizons = runs.view_for(row)(instances.contexts, instances.horizons, target)
    quantiles = model.predict(contexts, horizons, target)

    horizon = len(instances.horizons[0])
    expected = (len(instances), len(protocol.LEVELS), horizon)
    if quantiles.shape != expected:
        raise ValueError(f"{model_name}/{variant}: adapter returned {quantiles.shape}, "
                         f"expected {expected}")

    results.save_prediction(directory, case, target, quantiles)
    results.write_manifest(
        directory, case=case, model=model_name, variant=variant, task=task,
        horizon=horizon,
        native_levels=getattr(model, "native_levels", None),
        batch_size=getattr(model, "batch_size", None),
        num_samples=getattr(model, "num_samples", None),
        features=getattr(model, "features", None),
        # only the adapters that take a device record one; the others place themselves
        **({"device": arguments["device"]} if "device" in arguments else {}),
        instances_sha256=instances.fingerprint,
        retained=int(instances.retained.sum()),
        worst_residual=float(instances.residuals.max()),
    )

    retained = instances.retained
    scores = metrics.relmae(quantiles[:, protocol.MEDIAN_INDEX, :], instances.truth,
                            instances.context_targets)[retained]
    print(f"{case:<16} {row.label}: gmean relMAE {metrics.gmean(scores):.4f} "
          f"over {len(scores)} instances")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=tuple(models.ADAPTERS))
    parser.add_argument("--variant", default=None,
                        help="tsicl: forecast | impute; moirai1: large; "
                             "tabpfn: zero-shot | running-index; "
                             "chronos2, tirex2: zero-shot | past-only | univariate; "
                             "otherwise zero-shot")
    parser.add_argument("--case", default=None,
                        help="contemporaneous, shift<scale>, lag<max>, offset<delta> or "
                             "xmind_d<delta>_<source>_a<alpha>; "
                             "omit to run every case the registry lists for the model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true", help="rerun even if already complete")
    parser.add_argument("--results-root", type=Path, default=None,
                        help="write somewhere other than results/ (for verification runs)")
    arguments = parser.parse_args()

    selected = runs.jobs(arguments.model, arguments.case, arguments.variant)
    if not selected:
        raise SystemExit(f"no reported run for model={arguments.model!r} "
                         f"case={arguments.case!r} variant={arguments.variant!r}")

    # one model instance per variant, shared across that variant's cases: loading is slower than
    # predicting here, and the shift sweep asks for ten cases in a row
    cache = {}

    def loader_for(row, case):
        # keyed by the timestamp interval too: one invocation can cover variants that lay their
        # instances out differently, and the adapters take that at construction
        key = (row.key, frequency(case))

        def load():
            if key not in cache:
                cache[key] = models.load(
                    row.model, **adapter_arguments(row.model, row.variant, arguments.device,
                                                   frequency(case)))
            return cache[key]
        return load

    for row, case in selected:
        run(row.model, row.variant, case, device=arguments.device, force=arguments.force,
            root=arguments.results_root, loader=loader_for(row, case))


if __name__ == "__main__":
    main()
