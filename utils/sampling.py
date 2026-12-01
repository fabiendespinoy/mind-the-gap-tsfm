"""Construction of the nowcasting samples: target windows and reference-context draws.

One implementation, used both by the runners that feed the models and by the scoring that
recovers ground truths and baselines afterwards. The models are only comparable to one another
because every run sees the same samples, which holds exactly as long as this is the only place
that constructs them.

The draws come from the `random` and `numpy.random` global streams, seeded once per (case, seed)
at the start of the replay, so the sequence depends on the iteration order: recordings, then
channels, then windows. Model inference must not disturb those streams; `seed_guard` wraps a call
that might.
"""

import random
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .protocol import CURRENT_CONTEXT, LEVELS, REFERENCE_CONTEXT, SEED, STRIDE, WINDOW


def target_windows(n_rows):
    """Start indices of the target windows of a recording of `n_rows` steps.

    Windows are WINDOW steps long at a stride of STRIDE, and a final window flush with the end is
    appended when the stride does not land there. Only the first CURRENT_CONTEXT steps of each are
    predicted, so the last STRIDE steps of the recording never serve as a target.
    """
    starts = list(range(0, n_rows - WINDOW + 1, STRIDE))
    if starts and starts[-1] + WINDOW < n_rows:
        starts.append(n_rows - WINDOW)
    return starts


@dataclass
class Sample:
    """One nowcasting instance."""
    file: str           # target recording, with extension
    stem: str           # target recording, without extension
    channel: str        # channel withheld over the current context
    index: int          # position in the target window sequence of this recording
    current: pd.DataFrame     # (CURRENT_CONTEXT, n_channels) the window to predict
    reference: pd.DataFrame   # the context drawn from another recording


@contextmanager
def seed_guard():
    """Leave the global random streams exactly as they were, so a model call cannot shift the draws."""
    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def iter_samples(case, seed=SEED):
    """Yield every Sample of a test case, in construction order."""
    np.random.seed(seed)
    random.seed(seed)

    cache = {}

    def read(name):
        if name not in cache:
            cache[name] = pd.read_csv(case.folder / name)
        return cache[name]

    for csv_file in case.targets:
        data = read(csv_file)
        starts = target_windows(len(data))
        stem = csv_file[:-4] if csv_file.endswith(".csv") else csv_file

        for channel in data.columns:
            for i, start in enumerate(starts):
                # The draw sequence: a recording other than the current one, then, in slice mode,
                # an offset into it. Both consume the global streams and must stay in this order.
                ref_file = random.choice([f for f in case.context_pool if f != csv_file])
                ref_data = read(ref_file)
                if case.context_mode == "whole_file":
                    reference = ref_data
                else:
                    offset = np.random.randint(0, len(ref_data) - REFERENCE_CONTEXT + 1)
                    reference = ref_data.iloc[offset:offset + REFERENCE_CONTEXT]

                yield Sample(
                    file=csv_file, stem=stem, channel=channel, index=i,
                    current=data.iloc[start:start + CURRENT_CONTEXT].reset_index(drop=True),
                    reference=reference.reset_index(drop=True),
                )


def baselines(case, seed=SEED):
    """Ground truths and covariate-blind baselines -> {(stem, channel): (truth, median, quantiles)}.

    truth     (n_windows, CURRENT_CONTEXT)  the withheld channel over the current context
    median    (n_windows,)                  median of the drawn reference context's target channel
    quantiles (n_windows, len(LEVELS))      its empirical quantiles at LEVELS

    The baseline is a statistic of the very context the model was shown, so it is the trivial
    predictor that ignores the covariates but keeps the level information.
    """
    acc = {}
    for s in iter_samples(case, seed):
        ref = s.reference[s.channel].to_numpy()
        acc.setdefault((s.stem, s.channel), ([], [], [])) 
        truth, med, qs = acc[(s.stem, s.channel)]
        truth.append(s.current[s.channel].to_numpy())
        med.append(np.median(ref))
        qs.append(np.quantile(ref, LEVELS))
    return {k: (np.asarray(t), np.asarray(m), np.asarray(q)) for k, (t, m, q) in acc.items()}
