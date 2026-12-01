"""Beijing preprocessing: one contiguous daily series per monitoring site.

The source under `raw/` is the BeijingPM25Quality regression task, in windowed multi-site form
(see `README.md`): each instance is one 24-hour, hourly window for a single site and day, and
the instances of a split are the twelve sites concatenated, each site's block restarting at the
split's first date with unmeasured days dropped.

The vendored MuViS fork (`muvis/` at the repository root) first reads the two `.ts` files and
linearly interpolates the missing hours within each instance, writing the cleaned instances to
`interim/`. Then, per split:
  1. the daily mean of each of the nine measurement channels, over the instance's 24 hours;
  2. the PM2.5 target appended as a tenth channel;
  3. instances grouped into site blocks, a block boundary being a date that moves backwards;
  4. each site reindexed onto the split's common daily grid, so all site files share a start
     date and a length and the dropped days appear as missing rows;
  5. those missing days filled by time interpolation, edge gaps by the nearest value.

Every site is therefore a gap-free, NaN-free daily series described by a single (start, "1D")
pair, and the written files are numeric-only, without a timestamp column:

    train/  12 sites x 1036 days from 2013-03-01
    test/   12 sites x  425 days from 2016-01-01

Nowcasting uses the test-site files as targets and draws each reference context from a whole
train-site file.

Usage (from anywhere; paths are relative to this file), in the `data` environment:
    python preprocess.py
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RAW = os.path.join(HERE, "raw")
SRC = os.path.join(HERE, "interim")
OUT = os.path.join(HERE, "processed")

# The fork is vendored rather than installed, so it is imported from its directory. It finds the
# two .ts files by the name of the directory holding them, which is why they sit one level down.
sys.path.insert(0, os.path.join(REPO, "muvis", "src"))
from muvis.data_utils.converters import BeijingPMQualityConverter  # noqa: E402

BeijingPMQualityConverter(raw_dir=os.path.join(RAW, "BeijingPM25Quality"), output_dir=SRC).run()

DIMS = [f"dim_{i}" for i in range(9)]
COLS = DIMS + ["PM2.5"]          # measurement channels first, target last

os.makedirs(OUT, exist_ok=True)

for split in ("train", "test"):
    df = pd.read_pickle(os.path.join(SRC, f"{split}_features.pkl"))
    n = len(df)

    # Each cell holds one 24-hour Series, so flattening a channel and reshaping to (-1, 24)
    # recovers the instances as rows and the hours as columns.
    flat = {c: np.concatenate(df[c].values) for c in DIMS}
    means = pd.DataFrame({c: flat[c].reshape(-1, 24).mean(axis=1) for c in DIMS})
    means["PM2.5"] = np.load(os.path.join(SRC, f"{split}_labels.npy")).astype(np.float64)

    # Instance date = the first hourly timestamp of the instance; each instance spans one day.
    dates = pd.to_datetime([df["dim_0"].iloc[i].index[0] for i in range(n)]).normalize()
    means.index = dates

    d = dates.values
    site = np.zeros(n, dtype=int)
    for i in range(1, n):
        site[i] = site[i - 1] + (1 if d[i] < d[i - 1] else 0)
    nsites = int(site.max()) + 1

    full = pd.date_range(dates.min(), dates.max(), freq="D")

    for k in range(nsites):
        sub = means[site == k]
        assert sub.index.is_unique, f"{split} site {k}: duplicate dates"

        daily = sub[COLS].reindex(full).interpolate(method="time", limit_direction="both")
        assert not daily.isna().any().any(), f"{split} site {k}: residual NaNs after filling"

        daily.to_csv(os.path.join(OUT, f"{split}_site{k}.csv"), index=False)

    print(f"{split}: {nsites} sites x {len(full)} days from {full[0].date()}")
