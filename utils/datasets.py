"""The nowcasting test cases: which recordings are targets, which supply reference contexts.

A test case names a set of recordings under `data/test/<dataset>/processed` and a policy for
drawing reference contexts from them. Two policies exist:

  "slice"      a REFERENCE_CONTEXT-length slice, starting at a uniformly random offset, of a
               randomly drawn recording other than the current one.
  "whole_file" the whole of the drawn recording, used where the recordings are shorter than
               REFERENCE_CONTEXT.

File order is fixed -- explicit, or sorted by name for revs_all -- rather than left to the
filesystem, because the draw
consumes it: `random.choice` indexes into `context_pool`, so a different order is a different
sequence of reference contexts. The Beijing order is the one the reported runs used.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "test"

# Sites in the order the reported runs iterate them (see the module docstring).
_BEIJING_SITES = (0, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8, 9)


@dataclass(frozen=True)
class TestCase:
    """Resolved recordings and reference-context policy for one test case.

    folder          directory holding the CSVs
    targets         recordings iterated as nowcasting targets, in order
    context_pool    recordings a reference context is drawn from, in order
    context_mode    "slice" or "whole_file"
    exclude_channel channel dropped from the aggregate, or None. Its marginal is degenerate
                    (frequently exactly zero), so the covariate-blind baseline collapses
                    toward zero and the ratio explodes on tiny absolute errors.
    freq            the recordings' sampling interval, as a pandas frequency; the models that take
                    a timestamp axis are given one at this spacing
    """
    name: str
    folder: Path
    targets: tuple
    context_pool: tuple
    context_mode: str
    freq: str
    exclude_channel: str = None


_JENA = DATA / "jena" / "processed"
_REVS = DATA / "revs" / "processed"
# One recording per event; each serves in turn as the current recording.
_REVS_THREE = ("20130223_01_02_03_grandsport_seg1.csv",
               "20130817_02_01_02_grandsport_seg11.csv",
               "20140222_02_01_03_250lm_seg1.csv")

_BEIJING = DATA / "beijing" / "processed"
_BEIJING_TEST = tuple(f"test_site{k}.csv" for k in _BEIJING_SITES)
_BEIJING_TRAIN = tuple(f"train_site{k}.csv" for k in _BEIJING_SITES)


def _jena(name, files):
    return TestCase(name=name, folder=_JENA, targets=files, context_pool=files,
                    context_mode="slice", freq="10min")


def _revs(name, files):
    return TestCase(name=name, folder=_REVS, targets=files, context_pool=files,
                    context_mode="slice", freq="50ms", exclude_channel="brake")


TEST_CASES = {
    "jena_summer_summer": _jena("jena_summer_summer", ("summer_2011.csv", "summer_2012.csv")),
    "jena_winter_summer": _jena("jena_winter_summer", ("summer_2012.csv", "winter_2012.csv")),
    "revs": _revs("revs", _REVS_THREE),
    "revs_all": _revs("revs_all", tuple(sorted(p.name for p in _REVS.glob("*.csv")))),
    # The test-split series are the targets; each reference context is a whole training-split
    # series, which therefore predates the window of interest and may come from another site.
    "beijing": TestCase(
        name="beijing", folder=_BEIJING, targets=_BEIJING_TEST, context_pool=_BEIJING_TRAIN,
        context_mode="whole_file", freq="1D", exclude_channel="dim_7"),
}


def load(name):
    """The TestCase called `name`."""
    if name not in TEST_CASES:
        raise ValueError(f"unknown test case {name!r}; known: {', '.join(TEST_CASES)}")
    return TEST_CASES[name]


def prediction_keys(test_case):
    """(recording stem, channel) of every prediction a run on this case produces."""
    keys = []
    for name in test_case.targets:
        columns = pd.read_csv(test_case.folder / name, nrows=0).columns
        keys += [(name[:-4], column) for column in columns]
    return keys
