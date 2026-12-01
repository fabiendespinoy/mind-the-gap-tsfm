"""Real-world series of Ghoroghchian et al. (2026) ("SimpleTimeBench"), fetched from source.

Their code was released with the arXiv version (October 2026) but does not include the data;
Appendix D pins the two real-world cases exactly, so the data can be rebuilt from source:

  - Delaware River, hourly streamflow discharge (USGS parameter 00060), 2024-03-05 to 2024-09-09.
    Gauge 01438500 (Montague, NJ) is the upstream covariate, 01463500 (Trenton, NJ) the downstream
    target; peak cross-correlation at 14 h. Raw 15-minute instantaneous values resampled to hourly,
    gaps forward-filled.
  - NVDA daily close, 2020-01-02 to 2025-12-31, weekends and holidays forward-filled. (Their
    covariate is the target shifted forward 16 days, i.e. synthetic, so only the close is needed.)

Used by the X-mind preemption sweep, which blends these series into the offset Noise Test
covariate, so the sweep speaks about the data on which they report Chronos-2
covariate underutilization.

Each series is cached as a CSV next to this file on first use; delete the cache to refetch.
"""

import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent

USGS_SITES = {"montague": "01438500", "trenton": "01463500"}
USGS_START, USGS_END = "2024-03-05", "2024-09-09"
NVDA_START, NVDA_END = "2020-01-02", "2025-12-31"


def _usgs(site: str) -> pd.Series:
    """Hourly discharge for one gauge: 15-minute instantaneous values, resampled, forward-filled."""
    url = (f"https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites={site}"
           f"&parameterCd=00060&startDT={USGS_START}&endDT={USGS_END}")
    raw = pd.read_csv(url, sep="\t", comment="#", low_memory=False)
    raw = raw[raw["agency_cd"] == "USGS"]                      # drop the dtype spec row
    value_col = next(c for c in raw.columns if c.endswith("_00060") or c.endswith("_00060_00000"))
    s = pd.Series(pd.to_numeric(raw[value_col], errors="coerce").to_numpy(),
                  index=pd.to_datetime(raw["datetime"]))
    return s.resample("1h").mean().ffill()


def _nvda() -> pd.Series:
    """Daily close on a calendar-day grid, weekends and holidays forward-filled.

    Split-adjusted: NVDA split 4:1 in 2021 and 10:1 in 2024, and an unadjusted series would carry
    two order-of-magnitude jumps that a z-scored window would read as structure."""
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/NVDA"
           f"?period1={int(pd.Timestamp(NVDA_START).timestamp())}"
           f"&period2={int(pd.Timestamp(NVDA_END).timestamp()) + 86400}&interval=1d")
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=60) as r:
        res = json.load(r)["chart"]["result"][0]
    s = pd.Series(res["indicators"]["quote"][0]["close"],
                  index=pd.to_datetime(res["timestamp"], unit="s").normalize()).dropna()
    return s.reindex(pd.date_range(NVDA_START, NVDA_END, freq="D")).ffill().dropna()


_BUILDERS = {
    "delaware_target":    lambda: _usgs(USGS_SITES["trenton"]),
    "delaware_covariate": lambda: _usgs(USGS_SITES["montague"]),
    "nvda":               _nvda,
}


def load(name: str) -> pd.Series:
    """Return one cached series, fetching it on first use. Keys: see _BUILDERS."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}.csv"
    if not path.exists():
        s = _BUILDERS[name]()
        s.to_csv(path, header=["value"], index_label="timestamp")
        print(f"fetched {name}: {len(s)} rows -> {path}")
    return pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")["value"]


if __name__ == "__main__":
    for key in _BUILDERS:
        s = load(key)
        d = np.diff(np.asarray(s, dtype=float))
        print(f"{key:<20} n={len(s):<6} {s.index[0].date()} .. {s.index[-1].date()}  "
              f"freq={pd.infer_freq(s.index)}  min={s.min():.4g} max={s.max():.4g}  "
              f"nan={int(s.isna().sum())}  |diff| median={np.median(np.abs(d)):.4g}")
