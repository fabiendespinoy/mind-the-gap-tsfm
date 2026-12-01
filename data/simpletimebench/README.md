# SimpleTimeBench series

The two real-world cases of Ghoroghchian et al. (2026). Their code was released with the arXiv
version (October 2026) but does not include the data; their Appendix D pins both exactly, so the
series are rebuilt from the original sources rather than copied: hourly Delaware River discharge
from the USGS gauges at Montague and Trenton, and NVDA's split-adjusted daily close. `fetch.py`
documents each choice and rewrites the CSVs beside it.

They are used by the X-mind preemption sweep, which blends a standardized window of one of them
into the leading covariate of the offset Noise Test.

## What is tracked

| file | source | tracked |
|---|---|---|
| `delaware_target.csv` | USGS NWIS, gauge 01463500 (Trenton, NJ) | yes: USGS data are in the public domain |
| `delaware_covariate.csv` | USGS NWIS, gauge 01438500 (Montague, NJ) | yes |
| `nvda.csv` | Yahoo Finance chart API | no: Yahoo's terms do not allow redistributing its data |

`nvda.csv` is fetched the first time the sweep asks for it (`fetch.load`), or ahead of time with
`python fetch.py` in this directory. The file the reported runs used had this SHA-256:

```
89ea6d5a2e31515c8bde703eea5887555549fe756a99c563b3c8564e9b6fad6b  nvda.csv
```

A refetch matches it only as long as Yahoo's history does not change. The close is
split-adjusted, so a split after 2025 would rescale the whole series by its ratio; the sweep
standardizes each window, so such a rescaling leaves the instances unchanged up to rounding, but
the checksum will differ.
