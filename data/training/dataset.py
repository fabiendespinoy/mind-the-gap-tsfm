"""Steps 3 and 4 of the continued-pretraining chain, and the chain itself: instances from series.

`kernelsynth.py` draws independent series, `reshape.py` groups them into samples, and this module
turns those samples into what the training script consumes:

1. `multivariatise` reads an .npy of independent series, shape (N, seq_len, C_in), and injects
   cross-variate structure. Samples are paired (0 and 1, 2 and 3, ...); each pair is normalised
   jointly, then a dependency DAG is drawn and applied to both members. Sharing the DAG within a
   pair is what makes the pair usable as a nowcasting instance: the two members are different
   realisations of the same relation, so one can serve as the reference context for the other.
   Different pairs get different relations, so the model sees a new coupling with every instance.

2. `npy_to_pt` assembles the instances themselves, in the layout the training script consumes. The
   protocol is the evaluation protocol -- a REFERENCE_CONTEXT-step reference block, DELIMITER NaN
   rows, a CURRENT_CONTEXT-step current block -- read from `utils.protocol` so that what the model
   is trained on and what it is tested on cannot drift apart.

The input series must be at least REFERENCE_CONTEXT + 2 * CURRENT_CONTEXT steps long. At the
published length of 1328 the split is exact: steps 0-1263 are the source's reference material and
steps 1264-1327 the target's current block.

`--split` runs the whole chain for one of the two published splits, under the settings of the
reported run (the defaults of its command-line arguments), and skips any stage whose output is already on
disk. The stages
also take explicit paths, so a single one can be rerun on other data.

Usage (from the repository root):
    python -m data.training.dataset --split all
    python -m data.training.dataset --input  synthetic.npy \
                                    --output synthetic_multivariatised.npy
"""

import argparse
import json
import random
from collections import namedtuple
from pathlib import Path

import numpy as np

from data.training import reshape
from utils import dag as dag_module
from utils.protocol import CURRENT_CONTEXT, DELIMITER, REFERENCE_CONTEXT, SEED

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROCESSED = HERE / "processed"

# Channels of the published training set: 3 independent base series per sample, grown to 11.
N_OUTPUT_CHANNELS = 11

# Per-channel offset drawn independently for the two members of a pair, applied after normalisation
# and before the DAG. The reference context and the current context then occupy different parts of
# the input range, as they do for real recordings from different sessions, so the model cannot treat
# the reference block's level as the answer's level.
CONTEXT_OFFSET_SCALE = 5.0

# The reported run couples channels contemporaneously. `utils.dag` can delay a source link, which
# makes the relation harder to locate, but nothing in the paper is trained on that variant.
USE_LAGS = False

# The two splits of the reported run: the base-series file, how many samples of it are used, and
# whether the instances are accompanied by distillation samples. Every other name follows from the
# source's: `synthetic.csv` -> `synthetic.npy` -> `synthetic_multivariatised.{npy,pt}`.
Split = namedtuple("Split", "source samples mode")
SPLITS = {
    "train": Split("synthetic.csv", 16384, "train"),
    "val": Split("synthetic_val.csv", 2048, "val"),
}


def normalize_pair(data_i: np.ndarray, data_j: np.ndarray) -> tuple:
    """Standardise a pair's base channels on statistics pooled over both members.

    Pooling is what keeps the pair comparable: normalising the two separately would remove the very
    level difference the offset then introduces deliberately, and per-member scaling would make the
    shared DAG describe a different relation in each member. Standardising at all keeps the
    transforms in a numerically stable range.
    """
    combined = np.concatenate([data_i, data_j], axis=0)
    mean = combined.mean(axis=0, keepdims=True)
    std = combined.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (data_i - mean) / std, (data_j - mean) / std


def save_dags(dags: dict, output_path) -> None:
    """Write the per-pair DAG descriptions beside the .npy they describe."""
    json_path = str(output_path).rsplit(".", 1)[0] + "_dags.json"
    with open(json_path, "w") as f:
        json.dump(dags, f, indent=2)
    print(f"  DAG descriptions saved to: {json_path}")


def multivariatise(input_path, output_path, n_output_channels: int = N_OUTPUT_CHANNELS,
                   seed: int = SEED, use_lags: bool = USE_LAGS,
                   context_offset_scale: float = CONTEXT_OFFSET_SCALE) -> None:
    """Inject cross-variate dependencies into an .npy of independent series, one DAG per pair.

    A single generator drives the whole file, so the result is reproduced from `seed` alone; the
    offsets are drawn before the DAG within each pair.
    """
    data = np.load(input_path)
    n_samples, seq_len, n_base = data.shape

    if n_samples % 2 != 0:
        raise ValueError(f"Number of samples must be even for pairing, got {n_samples}")
    if n_output_channels < n_base:
        raise ValueError(f"n_output_channels ({n_output_channels}) must be >= "
                         f"n_input_channels ({n_base})")

    rng = np.random.default_rng(seed)
    output = np.zeros((n_samples, seq_len, n_output_channels))
    n_pairs = n_samples // 2
    all_dags = {}

    for p in range(n_pairs):
        i, j = p * 2, p * 2 + 1

        di, dj = normalize_pair(data[i], data[j])

        if context_offset_scale > 0:
            offset_i = rng.uniform(-context_offset_scale, context_offset_scale, size=n_base)
            offset_j = rng.uniform(-context_offset_scale, context_offset_scale, size=n_base)
            di = di + offset_i[np.newaxis, :]
            dj = dj + offset_j[np.newaxis, :]

        dag = dag_module.generate_dag(n_base, n_output_channels, rng, use_lags=use_lags)

        output[i] = dag_module.apply_dag(di, dag)
        output[j] = dag_module.apply_dag(dj, dag)

        all_dags[f"pair_{p}_samples_{i}_{j}"] = dag_module.dag_to_dict(dag, n_base)

        if (p + 1) % 200 == 0 or p == n_pairs - 1:
            print(f"  Processed pair {p + 1}/{n_pairs}")

    n_nan = np.isnan(output).sum()
    if n_nan > 0:
        raise RuntimeError(f"Output contains {n_nan} NaN values!")

    np.save(output_path, output)
    save_dags(all_dags, output_path)
    print(f"Saved multivariatised data: {output.shape} -> {output_path}\n"
          f"  {n_pairs} pairs, each with a unique dependency DAG\n"
          f"  {n_base} base + {n_output_channels - n_base} derived channels")


def npy_to_pt(input_path, output_path, mode: str = "train", with_nans: bool = True,
              seed: int = SEED) -> None:
    """Assemble nowcasting instances from a multivariatised .npy and save them as a .pt.

    Each pair yields two instances, one per direction: the reference context comes from one member
    and the current context from the other, so the relation is shared but the realisation is not.
    The target channel is drawn per instance and the remaining channels become covariates, given
    over both blocks -- the current block's target is what the model has to produce, so it is the
    one thing not supplied.

    In `train` mode each instance is accompanied by a distillation sample: the source member's own
    REFERENCE_CONTEXT + CURRENT_CONTEXT steps, uninterrupted and with no cross-member stitching, so
    the model keeps its ordinary forecasting behaviour while it learns to read across the delimiter.
    """
    import torch

    data = np.load(input_path)
    n_samples, seq_len, n_channels = data.shape
    assert n_samples % 2 == 0, "Number of samples must be even"
    if seq_len < REFERENCE_CONTEXT + 2 * CURRENT_CONTEXT:
        raise ValueError(f"series of {seq_len} steps are too short for a "
                         f"{REFERENCE_CONTEXT} + {CURRENT_CONTEXT} split with a held-out current "
                         f"block of {CURRENT_CONTEXT}")

    rng = random.Random(seed)
    col_names = [f"ch{c}" for c in range(n_channels)]

    inputs = []
    inputs_distillation = []

    for p in range(n_samples // 2):
        i, j = p * 2, p * 2 + 1

        for src_idx, tgt_idx in [(i, j), (j, i)]:
            past_context = data[src_idx, : REFERENCE_CONTEXT + CURRENT_CONTEXT]
            current_context = data[tgt_idx, -CURRENT_CONTEXT:]

            blocks = [past_context[:REFERENCE_CONTEXT]]
            if with_nans:
                blocks.append(np.full((DELIMITER, n_channels), np.nan, dtype=np.float32))
            blocks.append(current_context)
            df_context = np.concatenate(blocks, axis=0).astype(np.float32)

            target_idx = rng.randrange(n_channels)
            target_name = col_names[target_idx]
            covariate_names = [c for c in col_names if c != target_name]
            covariate_indices = [k for k in range(n_channels) if k != target_idx]

            inputs.append({
                "target": df_context[:, target_idx],
                "past_covariates": {col_names[k]: df_context[:, k] for k in covariate_indices},
                "future_covariates": {col: None for col in covariate_names},
            })

            if mode == "train":
                inputs_distillation.append({
                    "target": past_context[:, target_idx].astype(np.float32),
                    "past_covariates": {col_names[k]: past_context[:, k].astype(np.float32)
                                        for k in covariate_indices},
                    "future_covariates": {},
                })

    final_inputs = inputs + inputs_distillation if mode == "train" else inputs

    torch.save(final_inputs, output_path)
    print(f"Saved .pt file: {output_path}\n"
          f"  Mode: {mode}\n"
          f"  Context samples: {len(inputs)}\n"
          f"  Distillation samples: {len(inputs_distillation)}\n"
          f"  Total entries: {len(final_inputs)}")


def build(input_path, output_path, mode: str = "train",
          n_output_channels: int = N_OUTPUT_CHANNELS, seed: int = SEED, use_lags: bool = USE_LAGS,
          context_offset_scale: float = CONTEXT_OFFSET_SCALE, with_nans: bool = True) -> None:
    """Run both of this module's stages: base .npy -> multivariatised .npy -> instances .pt."""
    output_path = Path(output_path)
    multivariatise(input_path, output_path, n_output_channels=n_output_channels, seed=seed,
                   use_lags=use_lags, context_offset_scale=context_offset_scale)
    npy_to_pt(output_path, output_path.with_suffix(".pt"), mode=mode, with_nans=with_nans,
              seed=seed)


def build_split(name, raw=RAW, processed=PROCESSED, force: bool = False, **settings) -> None:
    """Run the whole chain for one published split, skipping the stages already on disk."""
    split = SPLITS[name]
    source = Path(raw) / split.source
    stem = Path(split.source).stem
    base = Path(processed) / f"{stem}.npy"
    coupled = Path(processed) / f"{stem}_multivariatised.npy"
    instances = coupled.with_suffix(".pt")
    Path(processed).mkdir(parents=True, exist_ok=True)

    print(f"--- {name}: {split.samples} samples, mode {split.mode} ---")
    if force or not base.exists():
        if not source.exists():
            raise FileNotFoundError(
                f"{source} is missing. It is the output of the KernelSynth step: draw it with "
                f"`python -m data.training.kernelsynth`, which takes some hours, or "
                f"`--stand-in` for series of the right shape and no structure.")
        np.save(base, reshape.read(source, n_samples=split.samples))
        print(f"Saved base series: {base}")
    else:
        print(f"  base series already built: {base}")

    if force or not coupled.exists():
        multivariatise(base, coupled, **settings)
    else:
        print(f"  couplings already built: {coupled}")

    if force or not instances.exists():
        npy_to_pt(coupled, instances, mode=split.mode, seed=settings.get("seed", SEED))
    else:
        print(f"  instances already built: {instances}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=tuple(SPLITS) + ("all",),
                        help="run the whole chain for a published split, under its settings")
    parser.add_argument("--input", help=".npy of independent series, (n_samples, seq_len, n_base)")
    parser.add_argument("--output",
                        help="multivariatised .npy; the instances go to the same stem as .pt")
    parser.add_argument("--mode", default="train", choices=("train", "val"),
                        help="train adds a distillation sample per instance")
    parser.add_argument("--channels", type=int, default=N_OUTPUT_CHANNELS,
                        help="total channels after derivation")
    parser.add_argument("--offset-scale", type=float, default=CONTEXT_OFFSET_SCALE,
                        help="per-member level offset; 0 disables it")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lags", action="store_true",
                        help="delay some source links, rather than coupling contemporaneously")
    parser.add_argument("--no-delimiter", action="store_true",
                        help="stitch the two contexts without the NaN delimiter")
    parser.add_argument("--force", action="store_true",
                        help="rebuild stages whose output is already on disk")
    arguments = parser.parse_args()

    settings = dict(n_output_channels=arguments.channels, seed=arguments.seed,
                    use_lags=arguments.lags, context_offset_scale=arguments.offset_scale)

    if arguments.split:
        for name in (tuple(SPLITS) if arguments.split == "all" else (arguments.split,)):
            build_split(name, force=arguments.force, **settings)
    elif arguments.input and arguments.output:
        build(arguments.input, arguments.output, mode=arguments.mode,
              with_nans=not arguments.no_delimiter, **settings)
    else:
        parser.error("either --split, or both --input and --output")


if __name__ == "__main__":
    main()
