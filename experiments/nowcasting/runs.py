"""The runs that make up the reported nowcasting results.

A run is a model, a variant of it, and a delimiter length; a cell of the table is a run scored on
a test case, aggregated over the retrieval seeds. The labels here are the row labels of the table,
so the table is built from this list rather than from whatever directories happen to exist.
"""

from dataclasses import dataclass

CASES = ("jena_summer_summer", "jena_winter_summer", "revs", "beijing")
SEEDS = (42, 0, 1)
DEFAULT_SEED = 42

# Delimiter lengths swept for the open-weight model, to justify the L used everywhere else.
DELIMITER_SWEEP = (0, 1, 4, 8, 12, 16, 32, 64, 72, 128, 256)


@dataclass(frozen=True)
class Run:
    label: str          # row label in the reported table
    model: str
    variant: str
    delimiter: int

    @property
    def key(self):
        return (self.model, self.variant, self.delimiter)


TABLE_RUNS = (
    Run("Chronos-2",                            "chronos2", "zero-shot",             0),
    Run("Chronos-2",                            "chronos2", "zero-shot",            64),
    Run("Chronos-2 (CPT, targeted)",            "chronos2", "cpt-targeted",         64),
    Run("Chronos-2 (CPT, targeted + distill)",  "chronos2", "cpt-targeted-distill", 64),
    Run("Moirai-1 (large)",                     "moirai1",  "large",                 0),
    Run("Moirai-1 (large)",                     "moirai1",  "large",                64),
    Run("TS-ICL (forecast)",                    "tsicl",    "forecast",              0),
    Run("TS-ICL (forecast)",                    "tsicl",    "forecast",             64),
    Run("TS-ICL (impute)",                      "tsicl",    "impute",                0),
    Run("TS-ICL (impute)",                      "tsicl",    "impute",               64),
    Run("TabPFN-TS-3 (w/o derived features)",   "tabpfn",   "zero-shot",             0),
    Run("TiRex-2",                              "tirex2",   "zero-shot",             0),
    Run("TiRex-2",                              "tirex2",   "zero-shot",            64),
)

# Chronos-2 checkpoints, relative to the repository root, naming the directory that holds the
# weights themselves -- the training script writes them into a `finetuned-ckpt` subdirectory of
# the run. The open-weight model is downloaded rather than stored, so it has no directory.
CHECKPOINTS = {
    "zero-shot": None,
    "cpt-targeted": "checkpoints/cpt-targeted/finetuned-ckpt",
    "cpt-targeted-distill": "checkpoints/cpt-targeted-distill/finetuned-ckpt",
}


# The gluonts batch size each reported Moirai-1 run was produced with. Moirai draws sample paths
# from a stream seeded once per call and consumed in batch order, so this is part of the protocol:
# the same run at a different batch size gives different numbers. The reported runs chose it by
# retrying 4, 2, 1 until one fitted in memory, recording the winner only in a log, so the values
# below were recovered by re-predicting the leading windows of each run at every candidate and
# keeping the size that reproduced what was already on disk (agreement ~3e-8, against ~1e-1 for a
# wrong size). They are therefore part of the run definition, not a tuning choice.
#
# 4 (from log)     the sweep log records this size, but it no longer fits this GPU, so it could
#                  not be re-verified
# 4 (from script)  the Slurm script that produced the two Revs runs passes `--batch-size 4`. They
#                  ran on the cluster's L4, and 4 does not fit a 16 GB card, so they cannot be
#                  reproduced here -- on that hardware, with this environment, they can.
# 2 (rerun)        not recovered but produced: the two jena_summer_summer runs at seed 42 were
#                  rerun here at the default size and their predictions replaced, so the value
#                  is what the run used rather than what a search inferred. Their manifests
#                  record it.
MOIRAI_BATCH_SIZE = {
    ("jena_summer_summer", 0, 42): 2,
    ("jena_summer_summer", 0, 0): 2,
    ("jena_summer_summer", 0, 1): 2,
    ("jena_summer_summer", 64, 42): 2,
    ("jena_summer_summer", 64, 0): 2,
    ("jena_summer_summer", 64, 1): 2,
    ("jena_winter_summer", 0, 42): 2,
    ("jena_winter_summer", 0, 0): 2,
    ("jena_winter_summer", 0, 1): 2,
    ("jena_winter_summer", 64, 42): 2,
    ("jena_winter_summer", 64, 0): 2,
    ("jena_winter_summer", 64, 1): 2,
    ("revs", 0, 42): 4,          # from script
    ("revs", 64, 42): 4,         # from script
    ("beijing", 0, 42): 2,
    ("beijing", 0, 0): 4,        # from log
    ("beijing", 0, 1): 4,        # from log
    ("beijing", 64, 42): 2,
    ("beijing", 64, 0): 2,
    ("beijing", 64, 1): 2,
}

DEFAULT_MOIRAI_BATCH_SIZE = 2    # for a configuration that was never run before


def moirai_batch_size(case, delimiter, seed):
    """The batch size a Moirai run must use to reproduce its reported predictions."""
    return MOIRAI_BATCH_SIZE.get((case, delimiter, seed), DEFAULT_MOIRAI_BATCH_SIZE)


def seeds_for(run, case):
    """Retrieval seeds a run is reported on.

    Revs-all is single-seed for every model: at eighteen recordings it is the most expensive case
    there is, and the spread across seeds on Revs is already known to be small. Moirai-1 is
    single-seed on Revs too, because its lack of cross-variate skill is unambiguous at one seed and
    the remaining two were not worth the compute.
    """
    if case == "revs_all":
        return (DEFAULT_SEED,)
    if run.model == "moirai1" and case.startswith("revs"):
        return (DEFAULT_SEED,)
    return SEEDS


def reported_jobs():
    """(case, run, seed) of every configuration behind a reported number, without repeats.

    The main table over its cases and seeds, the all-recordings Revs variant at the default seed,
    and the delimiter ablation for the open-weight model. One definition, so the sweep that
    produces these runs and anything that looks for them cannot disagree.
    """
    seen, jobs = set(), []

    def add(case, run, seed):
        if (case, run.key, seed) not in seen:
            seen.add((case, run.key, seed))
            jobs.append((case, run, seed))

    for case in CASES:
        for run in TABLE_RUNS:
            for seed in seeds_for(run, case):
                add(case, run, seed)
    for run in TABLE_RUNS:
        if run.model != "moirai1":
            add("revs_all", run, DEFAULT_SEED)
    for delimiter in DELIMITER_SWEEP:
        for case in CASES:
            add(case, Run("Chronos-2", "chronos2", "zero-shot", delimiter), DEFAULT_SEED)
    return jobs
