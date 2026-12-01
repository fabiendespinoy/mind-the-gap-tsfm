"""Jena preprocessing: three one-month recordings at 10-minute resolution.

The source under `raw/` is the Jena climate record of the Max Planck Institute for
Biogeochemistry (see `README.md`), 10-minute measurements from 2009 to 2016.

Three one-month windows are cut from it, each running from 00:00 on the 20th of one month to
00:00 on the 20th of the next. Both ends are inclusive, so each recording is 31 * 144 + 1 =
4465 steps:

    summer_2011   2011-07-20 to 2011-08-20
    summer_2012   2012-07-20 to 2012-08-20
    winter_2012   2012-01-20 to 2012-02-20

The three wind channels (speed, maximum speed, direction) are dropped and the unit suffixes
are stripped from the remaining names, leaving eleven thermodynamic channels: p, T, Tpot,
Tdew, rh, VPmax, VPact, VPdef, sh, H2OC, rho. Each window is verified to be a gap-free
10-minute series, so the written files are numeric-only, without a timestamp column, and a
single (start, freq="10min") pair dates each in full.

Usage (from anywhere; paths are relative to this file), in the `data` environment:
    python preprocess.py
"""

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "raw", "max_planck_weather_ts.csv")
OUT = os.path.join(HERE, "processed")

WINDOWS = {
    "summer_2011.csv": ("2011-07-20 00:00:00", "2011-08-20 00:00:00"),
    "summer_2012.csv": ("2012-07-20 00:00:00", "2012-08-20 00:00:00"),
    "winter_2012.csv": ("2012-01-20 00:00:00", "2012-02-20 00:00:00"),
}
DROP = ["Date Time", "wv", "max. wv", "wd"]     # timestamp and wind channels
FREQ = pd.Timedelta("10min")

df = pd.read_csv(SRC)
df.columns = df.columns.str.replace(r"\s*\([^)]*\)", "", regex=True).str.strip()   # "T (degC)" -> "T"
times = pd.to_datetime(df["Date Time"], dayfirst=True)

os.makedirs(OUT, exist_ok=True)
for fname, (start, end) in WINDOWS.items():
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    i0 = times.searchsorted(start, side="left")     # first row >= start
    i1 = times.searchsorted(end, side="right")      # first row > end (end inclusive)

    t = times.iloc[i0:i1]
    assert t.iloc[0] == start and t.iloc[-1] == end, f"{fname}: window boundaries not on the grid"
    assert (t.diff().iloc[1:] == FREQ).all(), f"{fname}: gaps or duplicates inside the window"

    out = df.iloc[i0:i1].drop(columns=DROP)
    out.to_csv(os.path.join(OUT, fname), index=False)
    print(f"{fname}: {len(out)} rows x {out.shape[1]} channels ({start} to {end})")
