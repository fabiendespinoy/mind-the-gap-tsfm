"""Step 2 of the continued-pretraining chain: the base-series CSV, read back as one block per sample.

KernelSynth writes every series as a column and groups them in adjacent triplets, so the CSV is a
flat sheet of independent series with the sample boundaries implicit in the column order. This
restores them: (length, 3 * n_samples) columns become an (n_samples, length, 3) array, which is
what `dataset.py` couples.

The grouping is the only thing this step knows about the data; it is the inverse of a writing
convention, not a transformation. A width that is not a multiple of SERIES_PER_SAMPLE means the
file does not hold whole samples, and `--samples` is there for a file that carries trailing series
beyond the count the published run used.

Usage (from the repository root):
    python -m data.training.reshape --input  data/training/raw/synthetic.csv \
                                    --output data/training/processed/synthetic.npy
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data.training.kernelsynth import LENGTH, SERIES_PER_SAMPLE


def read(input_path, n_samples=None):
    """Read the base-series CSV as (n_samples, length, SERIES_PER_SAMPLE)."""
    series = pd.read_csv(input_path).to_numpy()

    if n_samples is not None:
        series = series[:, : n_samples * SERIES_PER_SAMPLE]
    if n_samples is not None and series.shape[1] < n_samples * SERIES_PER_SAMPLE:
        raise ValueError(f"{input_path} holds {series.shape[1] // SERIES_PER_SAMPLE} samples, "
                         f"fewer than the {n_samples} asked for")
    if series.shape[1] % SERIES_PER_SAMPLE:
        raise ValueError(f"{input_path} holds {series.shape[1]} series, which is not a whole "
                         f"number of {SERIES_PER_SAMPLE}-channel samples")
    if series.shape[0] != LENGTH:
        raise ValueError(f"{input_path} holds series of {series.shape[0]} steps; the protocol "
                         f"needs {LENGTH}")
    if np.isnan(series).any():
        raise ValueError(f"{input_path} holds {int(np.isnan(series).sum())} missing values")

    samples = series.shape[1] // SERIES_PER_SAMPLE
    return series.reshape(LENGTH, samples, SERIES_PER_SAMPLE).transpose(1, 0, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="base-series CSV")
    parser.add_argument("--output", required=True, help=".npy to write")
    parser.add_argument("--samples", type=int, default=None,
                        help="keep only the first n samples, dropping trailing series")
    arguments = parser.parse_args()

    samples = read(arguments.input, n_samples=arguments.samples)
    output_path = Path(arguments.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, samples)
    print(f"Saved base series: {samples.shape} -> {output_path}")


if __name__ == "__main__":
    main()
