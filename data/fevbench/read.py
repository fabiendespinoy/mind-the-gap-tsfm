"""The fev-bench result files, read without the `fev` package.

Each file is one model's run over the benchmark's 100 tasks, one row per task, with the metrics as
columns. That is all the figures need, and reading it with pandas keeps them out of an environment
of their own -- `fev.pivot_table` does the same join, and was what the reported figures used.

A skill score is one minus the geometric mean of the per-task ratio against the seasonal-naive
baseline, which is the aggregation the leaderboard publishes and the same functional form as the
relMAE used everywhere else in the paper: a geometric mean of per-task ratios against a
covariate-blind reference.

Usage (from the repository root):
    python -m data.fevbench.read
"""

from pathlib import Path

import pandas as pd

from utils.metrics import gmean

DIRECTORY = Path(__file__).resolve().parent
BASELINE = "seasonal-naive"
METRIC = "MASE"
SETTINGS = ("cross", "nocross")


def name(variant, setting="cross", model="chronos2"):
    """The file a run is stored under: model, variant, cross-learning setting.

    The variants are those of `experiments/training/runs.py`, plus `zero-shot` for the released
    weights, so a checkpoint and its scores here are named the same thing.
    """
    return f"{model}-{variant}-{setting}"


def path(name):
    """The file holding one run's scores."""
    return DIRECTORY / f"{name}.csv"


def scores(name, metric=METRIC):
    """{task: metric} for one run, indexed by task."""
    frame = pd.read_csv(path(name))
    return frame.set_index("task_name")[metric]


def table(names, metric=METRIC):
    """One task-by-run frame of `metric`, for runs that are to be compared task by task.

    Every run is required to cover every task the others do. A benchmark run that stopped early
    would otherwise be compared on a different set of tasks from its neighbours, and a scatter of
    one against another would quietly be a scatter of two different benchmarks.
    """
    frame = pd.concat({name: scores(name, metric) for name in names}, axis=1)
    incomplete = frame.columns[frame.isna().any()].tolist()
    if incomplete:
        raise ValueError(f"{metric}: {', '.join(incomplete)} did not cover every task")
    return frame


def skill(name, metric=METRIC, baseline=BASELINE):
    """One minus the geometric mean of this run's per-task ratio against the baseline.

    Tasks either side is missing are dropped, so a run that did not cover the whole benchmark is
    still comparable on what it did cover; `covered` says how many were used.
    """
    ratio = (pd.concat([scores(name, metric).rename("model"),
                        scores(baseline, metric).rename("baseline")], axis=1)
             .dropna()
             .pipe(lambda f: f["model"] / f["baseline"]))
    return 1.0 - gmean(ratio.to_numpy()), len(ratio)


def main():
    for name in sorted(p.stem for p in DIRECTORY.glob("*.csv") if p.stem != BASELINE):
        value, covered = skill(name)
        print(f"{name:52} {METRIC} skill {value:.4f} over {covered} tasks")


if __name__ == "__main__":
    main()
