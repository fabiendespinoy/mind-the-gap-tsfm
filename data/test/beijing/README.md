# Beijing

Nowcasting test case built from the Beijing Multi-Site Air-Quality record: nine measurement
channels plus PM2.5, at twelve monitoring sites, as daily series.

## raw/ (not tracked)

`BeijingPM25Quality/`, holding the BeijingPM25Quality task of the Monash/UEA/UCR time series
regression archive (Tan et al., 2020) as its Zenodo record distributes it,
https://zenodo.org/records/3902671: two `.ts` files in windowed multi-site form, one instance per
site and day, each holding 24 hourly values of nine channels and labelled with that day's PM2.5.
The task is itself a reformulation of the Beijing Multi-Site Air-Quality data of Zhang et al.
(2017).

```
a8e7acf1b2e9f0ccc767c2e81a54a3f16caca0b55cce8ad8023102f82ed5b61c  BeijingPM25Quality/BeijingPM25Quality_TRAIN.ts
ea8e2e3ef619520ff9878fbcf36e617d75610c3c6343d82f2314f64629ecceb0  BeijingPM25Quality/BeijingPM25Quality_TEST.ts
```

## interim/ (not tracked)

The first step of `preprocess.py`: the two `.ts` files read and cleaned as in MuViS (Brandt et
al., 2026), by the vendored fork under `muvis/` at the repository root, which linearly
interpolates missing hourly values within each instance.

| file | contents |
|---|---|
| `train_features.pkl` | `DataFrame(11918, 9)`, columns `dim_0 … dim_8`; each cell a 24-value hourly `Series` for one site-day. Days from 2013-03-01 to 2015-12-31. |
| `train_labels.npy`   | `(11918,)` PM2.5 values, stored as strings and cast on load. |
| `test_features.pkl`  | `DataFrame(5048, 9)`, same shape of cell. Days from 2016-01-01 to 2017-02-28. |
| `test_labels.npy`    | `(5048,)` PM2.5 values. |

Instances are the twelve sites concatenated: each site's block restarts at the split's first
date, and days absent from the archive are simply missing — 514 of 12432 site-days (4.1%) in
train, in gaps of up to 62 days, and 52 of 5100 (1.0%) in test.

In the `data` environment these four files are, byte for byte:

```
e0959287c88c2997695f5b26470d38899366c17cd40c5cb3eb587d1d2d0736d5  test_features.pkl
4434b6000facd44e742635030bd540e1b2bfcae0d7ea6fe5d7851611f2986fff  test_labels.npy
711c2adbcbfc16b31d06835593aa9888cdc772c887661e699d6192acc01326d1  train_features.pkl
85ed0ca94302ef8eeff0fc7dc5114c108595fa577fb460d36abd872e05a507fa  train_labels.npy
```

## processed/

The rest of `python preprocess.py`, run in the `data` environment, writes 24 numeric-only CSVs,
one per site and split, reproducing the tracked files byte for byte:

| split | files | rows | start | freq |
|---|---|---|---|---|
| train | `train_site0.csv … train_site11.csv` | 1036 | 2013-03-01 | 1 day |
| test  | `test_site0.csv … test_site11.csv`   | 425  | 2016-01-01 | 1 day |

Columns, in order:

| column | quantity |
|---|---|
| `dim_0` | SO₂ |
| `dim_1` | NO₂ |
| `dim_2` | CO |
| `dim_3` | O₃ |
| `dim_4` | temperature |
| `dim_5` | pressure |
| `dim_6` | dew point |
| `dim_7` | rainfall |
| `dim_8` | wind speed |
| `PM2.5` | PM2.5 |

Each file is a gap-free, NaN-free daily series, so a single (start, freq) pair dates it in
full. `dim_7` (rainfall) is zero on almost every day; its degenerate marginal is why it is
excluded from the aggregate reported for this test case.

Nowcasting uses the test-site files as targets and draws each reference context from a whole
train-site file, which therefore predates the window of interest and may come from a different
site.

## Licence

The Beijing Multi-Site Air-Quality data (Chen, 2017, UCI Machine Learning Repository,
https://doi.org/10.24432/C5RK5G) and the BeijingPM25Quality task of the regression archive
(https://doi.org/10.5281/zenodo.3902671) are both licensed under [CC BY
4.0](https://creativecommons.org/licenses/by/4.0/). The files under `processed/` are modified --
the archive's windows reassembled into per-site daily series -- and are distributed under CC BY 4.0,
not under the licence at the repository root; see `LICENSE` in this directory.

## References

- Tan, Bergmeir, Petitjean, Webb. *Monash University, UEA, UCR time series regression archive.* arXiv:2006.10996, 2020.
- Zhang, Guo, Dong, He, Xu, Chen. *Cautionary tales on air-quality improvement in Beijing.* Proc. R. Soc. A 473(2205), 2017.
- Brandt et al. *MuViS: Multimodal virtual sensing benchmark.* arXiv:2603.24602, 2026.
