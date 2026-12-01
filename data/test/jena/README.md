# Jena

Nowcasting test case built from the Jena climate record: eleven thermodynamic channels
measured at 10-minute resolution, cut into three one-month recordings.

## raw/ (not tracked)

`max_planck_weather_ts.csv` — the record of the weather station of the Max Planck Institute
for Biogeochemistry in Jena, Germany, as a single CSV: 420,551 rows from 2009-01-01 00:10 to
2017-01-01 00:00, a `Date Time` column (`DD.MM.YYYY HH:MM:SS`) and 14 channels.

```
dc8b155b64c2e7553e8cde3c8cc6a5824e1c818313b000997719e10a04886bb9  max_planck_weather_ts.csv
```

Source: the record of the Max Planck Institute for Biogeochemistry weather station
(https://www.bgc-jena.mpg.de/wetter/), taken from the Kaggle packaging of the 2009–2016 range
as a single CSV, https://www.kaggle.com/datasets/arashnic/max-planck-weather-dataset. The
`max_planck_weather_ts.csv` inside that archive matches the checksum above byte for byte.

## processed/

`python preprocess.py` writes three numeric-only CSVs, each a one-month window running from
00:00 on the 20th of one month to 00:00 on the 20th of the next. Both ends are inclusive, so
each is 31 × 144 + 1 = 4465 steps at a 10-minute frequency, verified gap-free:

| file | window | temperature |
|---|---|---|
| `summer_2011.csv` | 2011-07-20 → 2011-08-20 | 7.8 to 29.2 °C |
| `summer_2012.csv` | 2012-07-20 → 2012-08-20 | 7.5 to 35.6 °C |
| `winter_2012.csv` | 2012-01-20 → 2012-02-20 | −21.0 to 7.9 °C |

The three wind channels (speed, maximum speed, direction) are dropped and the unit suffixes
stripped from the remaining names, leaving eleven channels tied to one another by
thermodynamic relations:

| column | quantity | unit |
|---|---|---|
| `p` | pressure | mbar |
| `T` | temperature | °C |
| `Tpot` | potential temperature | K |
| `Tdew` | dew point | °C |
| `rh` | relative humidity | % |
| `VPmax` | saturation vapour pressure | mbar |
| `VPact` | actual vapour pressure | mbar |
| `VPdef` | vapour pressure deficit | mbar |
| `sh` | specific humidity | g/kg |
| `H2OC` | water-vapour concentration | mmol/mol |
| `rho` | air density | g/m³ |

Because each recording is gap-free, a single (start, freq="10min") pair dates it in full, and
the files carry no timestamp column.

The paper pairs them into two test cases: summer↔summer from `summer_2011` and `summer_2012`,
and winter↔summer from `winter_2012` and `summer_2012`. Within a pair, each recording serves
in turn as the current recording, with its reference contexts drawn from the other. In
winter↔summer the two temperature ranges barely overlap while the same relations hold among
the channels.

## Licence

The station record is published by the Max Planck Institute for Biogeochemistry under [CC BY
4.0](https://creativecommons.org/licenses/by/4.0/), per its terms of use at
https://www.bgc-jena.mpg.de/wetter/weather_data.html. (The Kaggle packaging is labelled CC0, but a
re-upload cannot change the licence of the source.) The files under `processed/` are modified --
cut into three one-month recordings of the channels listed above -- and are distributed under CC BY
4.0, not under the licence at the repository root; see `LICENSE` in this directory.

## References

- Max Planck Institute for Biogeochemistry. *Jena climate dataset.* https://www.bgc-jena.mpg.de/wetter/, 2009–2016.
