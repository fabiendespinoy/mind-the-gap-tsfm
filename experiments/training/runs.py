"""The four continued-pretraining runs: two ingredients, and their cross.

Continued pretraining is reported as an ablation over two ingredients, each a switch of
`Chronos2Pipeline.fit`:

    targeted   every parameter is frozen but those of the group-attention layers, so only the
               cross-channel weights move -- 28.3M of 119.5M
    distill    the forecasting samples are trained on beside the nowcasting instances, with their
               pinball loss replaced by the MSE against the frozen model's own quantiles, so the
               model keeps its forecasting behaviour while it learns to read across the delimiter

The two are independent, so the runs are their cross. They differ in nothing else -- same data,
same hyperparameters, same seed -- except that distillation consumes the training file whole while
the runs without it use its nowcasting half alone, the forecasting samples being what distillation
is computed on.

The reported model is `cpt-targeted`. The nowcasting table carries it beside
`cpt-targeted-distill`, and the fev-bench figure carries all four; `data/fevbench/` names its
score files by these same variants, and `checkpoints/<variant>/finetuned-ckpt` is where a run
writes, which is where `experiments/nowcasting/runs.py` looks for it.
"""

from dataclasses import dataclass
from pathlib import Path

from utils import results
from utils.protocol import CURRENT_CONTEXT, SEED


@dataclass(frozen=True)
class Variant:
    label: str          # as the figures label it; the model is Chronos-2 throughout
    distill: bool
    freeze: bool


# Every name states which parameters the run trains, `full` being the pipeline's own word for
# training all of them, so the two ingredients are read off the name rather than looked up.
VARIANTS = {
    "cpt-full":             Variant("CPT, full",                    False, False),
    "cpt-full-distill":     Variant("CPT, full + distill",          True,  False),
    "cpt-targeted":         Variant("CPT, targeted",                False, True),
    "cpt-targeted-distill": Variant("CPT, targeted + distill",      True,  True),
}

# The starting point, pinned by revision: the reported runs began from this state of the open
# weights. `main` has moved since, but only its model card has changed: the weights and config are
# the same at every revision since the release, so the unpinned inference runs load these too.
BASE = "amazon/chronos-2"
REVISION = "0f8a440441931157957e2be1a9bce66627d99c76"

# Untuned, and not the pipeline's defaults, which are 1e-6 over 1000 steps at a batch of 256.
# `BATCH_SIZE` counts channel rows rather than instances, so an 11-channel instance takes eleven of
# them and a step sees about twelve instances. The horizon is the protocol's current context: the
# model is trained to produce exactly the block the evaluation withholds.
LEARNING_RATE = 1e-5
NUM_STEPS = 10_000
BATCH_SIZE = 128
PREDICTION_LENGTH = CURRENT_CONTEXT
LOGGING_STEPS = 100
TRAINING_SEED = SEED

# Where a run writes. `fit` puts the selected weights in a `finetuned-ckpt` directory below this,
# which is the path `experiments/nowcasting/runs.CHECKPOINTS` names -- anchored at the repository
# rather than at the working directory, so that the run that trains a checkpoint and the run that
# evaluates it cannot disagree about where it is.
CHECKPOINTS = results.REPO / "checkpoints"


def directory(variant, root=CHECKPOINTS):
    """The output directory of one run."""
    return Path(root) / variant
