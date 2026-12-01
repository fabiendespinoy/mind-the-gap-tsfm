"""Build the reported nowcasting table from the results tree.

A cell is one run scored on one test case: the per-window metrics are aggregated to a single
value per retrieval seed, and those are combined by geometric mean, so a cell carries the same
aggregation at every level.

Nothing here runs a model. It reads the predictions a run wrote and the manifest beside them,
and refuses a run whose manifest disagrees with the protocol currently in force.

Usage (from the repository root):
    python -m experiments.nowcasting.table [--metric relmae|relwql] [--levels native9|all]
"""

import argparse
from functools import lru_cache

import pandas as pd

from utils import datasets, metrics, protocol, results, sampling
from experiments.nowcasting import runs

LEVEL_MASKS = {"native9": protocol.NATIVE9_MASK, "all": None}


@lru_cache(maxsize=None)
def _baselines(case, seed):
    return sampling.baselines(datasets.load(case), seed)


def score_run(case, run, seed, level_mask=protocol.NATIVE9_MASK):
    """Per-window metrics of one run on one case at one seed."""
    directory = results.run_dir(case, run.model, run.variant, run.delimiter, seed)
    manifest = results.read_manifest(directory)
    if manifest is None:
        raise FileNotFoundError(f"{directory}: no manifest, so the run did not finish")
    results.check_protocol(manifest, directory)

    baselines = _baselines(case, seed)
    predictions = results.load_predictions(directory, baselines.keys())
    return metrics.score(baselines, predictions, level_mask)


def cell(case, run, metric="relmae", level_mask=protocol.NATIVE9_MASK, seeds=None):
    """One table cell: the run's value on this case, over its retrieval seeds.

    `seeds` overrides the seeds the run is reported on, for a table that compares cases whose
    reported seed sets differ and so has to put both sides on the same footing.
    """
    exclude = datasets.load(case).exclude_channel
    per_seed = [metrics.aggregate(score_run(case, run, seed, level_mask), metric, exclude)
                for seed in (seeds if seeds is not None else runs.seeds_for(run, case))]
    return metrics.gmean(per_seed)


def build(metric="relmae", level_mask=protocol.NATIVE9_MASK, cases=runs.CASES,
          table_runs=runs.TABLE_RUNS, seeds=None):
    """The table as a DataFrame, rows in the reported order."""
    rows = []
    for run in table_runs:
        rows.append({"model": run.label, "L": run.delimiter,
                     **{case: cell(case, run, metric, level_mask, seeds) for case in cases}})
    return pd.DataFrame(rows).set_index(["model", "L"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", default="relmae", choices=("relmae", "relwql"))
    parser.add_argument("--levels", default="native9", choices=tuple(LEVEL_MASKS))
    args = parser.parse_args()
    table = build(args.metric, LEVEL_MASKS[args.levels])
    print(f"\n{args.metric} on {args.levels} levels, geometric mean over seeds\n")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
