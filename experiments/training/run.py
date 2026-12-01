"""Continued pretraining of Chronos-2 on the synthetic nowcasting set.

One command per variant of `runs.VARIANTS`; the variant decides two flags and how much of the
training file is consumed, and nothing else differs between the four. The data is what
`data/training` builds, the starting weights are pinned by revision, and the selected checkpoint
lands where the nowcasting runner expects to find it.

Everything the training itself is not told here comes from `Chronos2Pipeline.fit`: a linear decay
with no warmup, fused AdamW, no weight decay, bf16 and TF32 where the device supports them, and --
because a validation set is given -- evaluation and a checkpoint every hundred steps, with the best
by validation loss loaded at the end. The manifest records what was chosen here.

The batch sampler draws from numpy's global stream, so the seed set below is what fixes the order
the instances are seen in.

Usage (from the repository root):
    python -m experiments.training.run --variant cpt-targeted
    python -m experiments.training.run --variant all
"""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.training import runs
from utils import protocol, results

# What `data/training` builds, anchored at the repository rather than at the working directory --
# as the builder's own paths are, so that the two cannot disagree about where the instances went.
DATA = results.REPO / "data" / "training" / "processed"
TRAIN = DATA / "synthetic_multivariatised.pt"
VALIDATION = DATA / "synthetic_val_multivariatised.pt"


def load(path):
    """One instance file, as the training pipeline takes it."""
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; build it with "
                                f"`python -m data.training.dataset --split all`")
    return torch.load(path, weights_only=False)


def split(entries, distill):
    """The inputs of one run, and its per-sample distillation flags.

    The training file is the nowcasting instances followed by one distillation sample each, so the
    halves are told apart by position. The order is checked rather than trusted: a nowcasting
    instance carries the delimiter and a distillation sample does not, which is enough to catch a
    file assembled in another order or a validation file passed by mistake.
    """
    if len(entries) % 2:
        raise ValueError(f"expected an even number of entries, got {len(entries)}")

    half = len(entries) // 2
    delimiter = int(np.isnan(entries[0]["target"]).sum())
    if delimiter != protocol.DELIMITER or np.isnan(entries[half]["target"]).any():
        raise ValueError(f"the file does not hold {half} nowcasting instances followed by {half} "
                         f"distillation samples: the first carries {delimiter} missing steps "
                         f"against the protocol's {protocol.DELIMITER}, and the entry at {half} "
                         f"{'does' if np.isnan(entries[half]['target']).any() else 'does not'} "
                         f"carry a delimiter")

    if not distill:
        return entries[:half], None
    return entries, [i >= half for i in range(len(entries))]


def selection_callback():
    """A callback that keeps which step the loaded checkpoint came from, for the manifest.

    `fit` returns a pipeline rather than the trainer, so the step the best validation loss was
    reached at -- the one thing about a run that is not decided before it starts -- would otherwise
    survive only in the TensorBoard log.
    """
    from transformers.trainer_callback import TrainerCallback

    class Selection(TrainerCallback):
        step = None
        loss = None

        def on_train_end(self, arguments, state, control, **kwargs):
            self.loss = state.best_metric
            if state.best_model_checkpoint:
                self.step = int(Path(state.best_model_checkpoint).name.rsplit("-", 1)[-1])

    return Selection()


def in_repo(path):
    """A path as the manifest records it: relative to the repository when inside it, so the record
    names the same file on every checkout."""
    path = Path(path).resolve()
    return str(path.relative_to(results.REPO)) if path.is_relative_to(results.REPO) else str(path)


def manifest(directory, name, variant, *, data, inputs, distillation, settings, selected):
    """Record what produced a checkpoint, beside the checkpoint."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "task": "training",
        "variant": name,
        "label": variant.label,
        "distill": variant.distill,
        "freeze_non_group_attention": variant.freeze,
        "base": {"model": runs.BASE, "revision": runs.REVISION},
        "data": {"train": in_repo(data[0]), "validation": in_repo(data[1]),
                 "instances": inputs, "distillation_samples": distillation},
        "protocol": {"reference_context": protocol.REFERENCE_CONTEXT,
                     "delimiter": protocol.DELIMITER,
                     "current_context": protocol.CURRENT_CONTEXT},
        "settings": settings,
        "selected": selected,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": results.git_commit(),
        "python": platform.python_version(),
    }
    (directory / results.MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    return record


def train(name, train_path=TRAIN, validation_path=VALIDATION, root=runs.CHECKPOINTS,
          learning_rate=runs.LEARNING_RATE, num_steps=runs.NUM_STEPS,
          batch_size=runs.BATCH_SIZE, seed=runs.TRAINING_SEED, force=False):
    """Run one variant, and write its checkpoint and manifest."""
    import torch
    from chronos import BaseChronosPipeline

    variant = runs.VARIANTS[name]
    directory = Path(runs.directory(name, root))
    if (directory / "finetuned-ckpt").exists() and not force:
        print(f"{name}: already trained at {directory}")
        return

    inputs, distillation = split(load(train_path), variant.distill)
    validation = load(validation_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- {name}: {variant.label} ---\n"
          f"  {len(inputs)} inputs, "
          f"{0 if distillation is None else sum(distillation)} of them distillation samples\n"
          f"  {len(validation)} validation instances, {num_steps} steps on {device}")

    settings = {"learning_rate": learning_rate, "num_steps": num_steps,
                "batch_size": batch_size, "prediction_length": runs.PREDICTION_LENGTH,
                "seed": seed, "device": device}

    selection = selection_callback()
    pipeline = BaseChronosPipeline.from_pretrained(runs.BASE, revision=runs.REVISION,
                                                   device_map=device)
    np.random.seed(seed)
    pipeline.fit(
        inputs=inputs,
        validation_inputs=validation,
        prediction_length=runs.PREDICTION_LENGTH,
        distill=distillation,
        freeze_non_group_attention=variant.freeze,
        learning_rate=learning_rate,
        num_steps=num_steps,
        batch_size=batch_size,
        output_dir=str(directory),
        seed=seed,
        logging_steps=runs.LOGGING_STEPS,
        report_to="tensorboard",
        logging_dir=str(directory / "tb_logs"),
        save_total_limit=2,
        callbacks=[selection],
    )
    if device == "cuda":
        torch.cuda.empty_cache()

    record = manifest(directory / "finetuned-ckpt", name, variant,
                      data=(train_path, validation_path), inputs=len(inputs),
                      distillation=0 if distillation is None else sum(distillation),
                      settings=settings,
                      selected={"step": selection.step, "validation_loss": selection.loss})
    print(f"  wrote {directory / 'finetuned-ckpt'}, selected step {selection.step} "
          f"(validation loss {selection.loss})")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=tuple(runs.VARIANTS) + ("all",))
    parser.add_argument("--train", default=TRAIN, help="the training instances")
    parser.add_argument("--validation", default=VALIDATION, help="the validation instances")
    parser.add_argument("--checkpoints", type=Path, default=runs.CHECKPOINTS,
                        help="where a run writes")
    parser.add_argument("--learning-rate", type=float, default=runs.LEARNING_RATE)
    parser.add_argument("--steps", type=int, default=runs.NUM_STEPS)
    parser.add_argument("--batch-size", type=int, default=runs.BATCH_SIZE,
                        help="channel rows per batch, not instances")
    parser.add_argument("--seed", type=int, default=runs.TRAINING_SEED)
    parser.add_argument("--force", action="store_true", help="retrain over an existing checkpoint")
    arguments = parser.parse_args()

    names = tuple(runs.VARIANTS) if arguments.variant == "all" else (arguments.variant,)
    for name in names:
        train(name, train_path=arguments.train, validation_path=arguments.validation,
              root=arguments.checkpoints, learning_rate=arguments.learning_rate,
              num_steps=arguments.steps, batch_size=arguments.batch_size, seed=arguments.seed,
              force=arguments.force)


if __name__ == "__main__":
    main()
