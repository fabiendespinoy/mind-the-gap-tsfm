"""Step 1 of the continued-pretraining chain: the independent base series.

The training set starts from univariate series drawn from a Gaussian-process prior -- KernelSynth
(Ansari et al., 2024): up to MAX_KERNELS kernels drawn with replacement from a fixed bank and
combined by random sums and products, then a single sample path from the resulting GP. Three such
series make up one training sample; they are independent, and every relation between them is
injected later, by `dataset.py`.

The prior itself is not reimplemented here. `chronos2/scripts/kernel-synth.py` holds it, and this
module imports that file and calls its `generate_time_series` unchanged, so the kernel bank and the
sampling path are the vendored snapshot's rather than a paraphrase of them. The file has not
changed upstream since May 2024 (`069df04`), and the copy here is byte-identical to the one the
published run drew from.

Three things about that run matter, because each is a way to get the data subtly wrong:

* **The kernel bank is built at the upstream length of 1024, not at LENGTH.** `KERNEL_BANK` is a
  module-level list, so it is built when the file is imported and every `ExpSineSquared` periodicity
  is fixed at `p / 1024`; assigning `LENGTH` afterwards lengthens `np.linspace(0, 1, LENGTH)` but
  does not rebuild the bank. The periodicities are therefore stretched by LENGTH / 1024 in units of
  time steps -- the first bank entry cycles every 31.1 steps, not 24. This is the prior the reported
  model was trained on, so the assignment stays where it is, below the import.

* **The published CSVs cannot be reproduced byte for byte.** The run that wrote them left the draw
  to the global numpy RNG, unseeded and spread over joblib workers, so its output depended on OS
  entropy and on how many cores the machine had. What is reproducible is the prior, not the file.
  `--seed` gives every series its own seed derived from one SeedSequence, which makes any run from
  this module repeatable at any `--jobs`; it does not recover the published draw.

* **A seed alone would not have been enough.** The GP sample path depends on the number of threads
  the BLAS library uses, because the covariance is numerically rank-deficient and near-tied
  eigenvalues leave the decomposition free to rotate within their subspace. The realisation changes
  at full scale while the distribution does not: the same seed gives four different series at one,
  two, four and eight threads. joblib sets the limit per worker from the core count, so an
  unconstrained draw is a function of the machine. `_draw` pins it to one thread, which is both
  reproducible and what the published run happened to do -- `Parallel(n_jobs=-1)` leaves each worker
  one thread on any machine.

Usage (from the repository root):
    python -m data.training.kernelsynth --output data/training/raw/synthetic.csv     --samples 16384
    python -m data.training.kernelsynth --output data/training/raw/synthetic_val.csv --samples 2048

Each series costs a GP sample over a LENGTH x LENGTH covariance, so the training split is some
hours: 96 series took 46 s on 16 cores, which puts its 49,152 at roughly 6.5 h and 1.3 GB of CSV.

References
    Ansari et al. *Chronos: learning the language of time series.* TMLR, 2024.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from utils.protocol import CURRENT_CONTEXT, REFERENCE_CONTEXT, SEED
from utils.results import REPO

# A sample is as long as one nowcasting instance needs it to be: the source member supplies a
# reference context and the 64 steps that follow it, and the target member supplies its own last
# CURRENT_CONTEXT steps, so a sample of this length splits exactly with nothing left over.
LENGTH = REFERENCE_CONTEXT + 2 * CURRENT_CONTEXT
SERIES_PER_SAMPLE = 3
MAX_KERNELS = 5

# What the published run wrote: one file per split, at the width its sample count implies.
PUBLISHED = {"synthetic.csv": 16384, "synthetic_val.csv": 2048}

_PRIOR = None


def prior():
    """The vendored KernelSynth prior, imported from its file on first use.

    By file name rather than `import kernel_synth`, which the hyphen rules out: nothing is renamed
    or copied, so the prior stays pinned to the snapshot in chronos2/. Deferred to first use because
    that file reaches gluonts and pyarrow for an Arrow writer it never uses here, and `reshape.py`
    imports this module for two constants -- drawing is the one step that needs the `kernelsynth`
    environment, and the steps after it must not inherit its dependencies.
    """
    global _PRIOR
    if _PRIOR is None:
        sys.path.insert(0, str(REPO / "chronos2" / "scripts"))
        _PRIOR = importlib.import_module("kernel-synth")
    return _PRIOR


def _draw(seed, max_kernels, length):
    """One series from the KernelSynth prior, drawn under `seed`.

    The length is set per call because each joblib worker imports the module afresh, and after the
    import, which is what leaves the kernel bank at upstream's 1024. Seeding the global RNG is what
    makes the draw repeatable: the kernel count, the kernels, the binary operators and the GP
    sample path are all taken from it, the last by way of `random_state=None` inside sklearn. The
    thread limit is the other half of repeatability, and the reason is in this module's docstring.
    """
    from threadpoolctl import threadpool_limits

    kernel_synth = prior()
    kernel_synth.LENGTH = length
    np.random.seed(seed)
    with threadpool_limits(limits=1):
        return kernel_synth.generate_time_series(max_kernels=max_kernels)["target"]


def generate(n_samples, max_kernels=MAX_KERNELS, seed=SEED, jobs=-1):
    """Draw `n_samples` * SERIES_PER_SAMPLE series from the KernelSynth prior."""
    from joblib import Parallel, delayed

    count = n_samples * SERIES_PER_SAMPLE
    # One seed per series rather than one per run, so that the result is independent of how the
    # work is divided; with the thread limit in `_draw`, `jobs` changes the wall time and nothing
    # else.
    seeds = np.random.SeedSequence(seed).generate_state(count, dtype=np.uint32)
    series = Parallel(n_jobs=jobs)(
        delayed(_draw)(int(s), max_kernels, LENGTH) for s in seeds)
    return np.column_stack(series)


def stand_in(n_samples, seed=SEED):
    """Series of the right shape and no structure, for exercising the stages downstream."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((LENGTH, n_samples * SERIES_PER_SAMPLE))


def write(series, output_path):
    """Write one series per column, in the layout `reshape.py` reads."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # `reshape.py` reads by position, so the header is documentation; it is the published run's.
    frame = pd.DataFrame(series, columns=[f"series_{i}" for i in range(series.shape[1])])
    frame.to_csv(output_path, index=False)
    print(f"Saved base series: {frame.shape[0]} steps x {frame.shape[1]} series -> {output_path}\n"
          f"  {frame.shape[1] // SERIES_PER_SAMPLE} samples of {SERIES_PER_SAMPLE} channels")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="CSV to write")
    parser.add_argument("--samples", type=int, required=True,
                        help=f"number of samples; each is {SERIES_PER_SAMPLE} columns")
    parser.add_argument("--stand-in", action="store_true",
                        help="write structureless series instead of drawing from the prior")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jobs", type=int, default=-1, help="joblib workers; -1 is every core")
    arguments = parser.parse_args()

    published = Path(arguments.output).name in PUBLISHED
    if arguments.stand_in and published:
        raise SystemExit(f"{Path(arguments.output).name} is a file name of the reported run; "
                         f"structureless series may not be written under it")

    if arguments.stand_in:
        series = stand_in(arguments.samples, seed=arguments.seed)
    else:
        print(f"Drawing {arguments.samples * SERIES_PER_SAMPLE} series of {LENGTH} steps, "
              f"seed {arguments.seed}, {MAX_KERNELS} kernels at most")
        series = generate(arguments.samples, seed=arguments.seed, jobs=arguments.jobs)
        if not np.isfinite(series).all():
            columns = np.flatnonzero(~np.isfinite(series).all(axis=0))
            raise SystemExit(f"{len(columns)} series are not finite (columns {columns[:8]} ...); "
                             f"nothing written, as `reshape.py` would reject the file")
        if published:
            print(f"  note: this is a fresh draw from the prior under seed {arguments.seed}, not "
                  f"the published {Path(arguments.output).name}, which was drawn unseeded")

    write(series, arguments.output)


if __name__ == "__main__":
    main()
