# Revs

Nowcasting test case built from the Revs Program Vehicle Dynamics Database: telemetry from
instrumented vintage race cars, recorded during live events, as one file per outing.

The source covers three events, 22 outings in total:

| event | dates | venue | vehicle | outings |
|---|---|---|---|---|
| 2013 Targa Sixty-Six | 2013-02-22 – 2013-02-23 | Palm Beach International Raceway | 1963 Chevrolet Corvette Grand Sport | 5 |
| 2013 Monterey Motorsports Reunion | 2013-08-10 – 2013-08-17 | Laguna Seca | 1963 Chevrolet Corvette Grand Sport | 8 |
| 2014 Targa Sixty-Six | 2014-02-21 – 2014-02-22 | Palm Beach International Raceway | 1965 Ferrari 250 LM | 9 |

## raw/ (not tracked)

The source database as the Stanford Digital Repository distributes it, one archive per event,
each unpacked into a directory of its own: one CSV per outing, beside the archive's `README.txt`,
which lists the outings with date, session, outing, driver and vehicle, and `channels.txt`. 9.3 GB
in all.

| directory | archive |
|---|---|
| `2013_Targa_Sixty_Six/` | https://purl.stanford.edu/yf219gg2055 |
| `2013_Monterey_Motorsports_Reunion/` | https://purl.stanford.edu/tt103jr6546 |
| `2014_Targa_Sixty_Six/` | https://purl.stanford.edu/hd122pw0365 |

```
5c041ef61e6be7e262542e18fe82b888e0cf1b14cb8a10ffce0537c40b755cfd  2013_Targa_Sixty_Six/20130222_01_01_03_grandsport.csv
2f34b792e8dd96d245703509d10cb804d55d78f4956ae6739086e3ba5289d453  2013_Targa_Sixty_Six/20130222_01_02_03_grandsport.csv
c60ceb1b495aafc34108049641973aefa38eb96e90f4cc0195decb1db39b114c  2013_Targa_Sixty_Six/20130222_02_01_03_grandsport.csv
412e38c1410f983f4fc5d54191702f9e56a13b79953e4832cdb280c2c9c74e36  2013_Targa_Sixty_Six/20130223_01_01_03_grandsport.csv
427124c6fdfc4a37255a54fda6020603b2ec9a96d1f07677eca6bdc2d889f8b1  2013_Targa_Sixty_Six/20130223_01_02_03_grandsport.csv
5f0a6bb872c1d206c1ce997ca167e0334ac7ec3d278e78082045c6202d1890d6  2013_Monterey_Motorsports_Reunion/20130810_01_01_01_grandsport.csv
8adac9b159a016ff5f5a145e345a419441b342908d232f3c585bb0024bbb5c66  2013_Monterey_Motorsports_Reunion/20130810_02_01_01_grandsport.csv
9620d0f3c6321422ae2289a8d99190ac48a9a97f997a0c3b778c68b52a13977a  2013_Monterey_Motorsports_Reunion/20130811_01_01_01_grandsport.csv
c2c84a5d13aac7738459a55a5ac1c65f152a1e79092b36a498b89f632a4d9eed  2013_Monterey_Motorsports_Reunion/20130811_02_01_01_grandsport.csv
01ebf60170f2a6ea9b86637ec5b5e97eae2952e39bb9e9c4a619e05c4af608d7  2013_Monterey_Motorsports_Reunion/20130815_01_01_02_grandsport.csv
85669741c76b67791e015eb787846816da34b169c5cff6d14d947e868bc3cf08  2013_Monterey_Motorsports_Reunion/20130816_01_01_02_grandsport.csv
437602fe3e585006d4482a0c6f5b00b1fade76355658a7c3751cbd94f8f12dc6  2013_Monterey_Motorsports_Reunion/20130817_01_01_02_grandsport.csv
1faf424669bb87051440074ab6f49eaf3fadc5dceea68e89705aaa1aa35d9b11  2013_Monterey_Motorsports_Reunion/20130817_02_01_02_grandsport.csv
70446f78c961e8a1a63b443792e1a55b0081eaad5cf23f0ec0e626582c8c74ec  2014_Targa_Sixty_Six/20140221_01_01_03_250lm.csv
774b6b72f867d989287f4645690e8b0dea91bbc5aeced974a7e03d7f346616d2  2014_Targa_Sixty_Six/20140221_01_02_03_250lm.csv
cdbd9a874bf538e4a888a52bbf08d2767dc6eb968d8530c3af273836b0b7534f  2014_Targa_Sixty_Six/20140221_02_01_03_250lm.csv
69f7f21032e09ac98b5c139829cf119e742c24b342fbd507a4aae84604ed9508  2014_Targa_Sixty_Six/20140221_03_01_03_250lm.csv
8889ecf8d8cb6aa54322bcb33b3e37b6e886eae81def4ce46fc90423de8f6071  2014_Targa_Sixty_Six/20140221_03_02_03_250lm.csv
4de7c14415a6e635ab186e5e6526c392617a191ab26611087c546852fc44c71e  2014_Targa_Sixty_Six/20140221_03_03_03_250lm.csv
24d7a2999b06d580bd9013ecad5bb3aa3088fa0d59b0c35449873fa930df9888  2014_Targa_Sixty_Six/20140221_04_01_03_250lm.csv
8ffe0dafc876c26216ef5e7647cbd10bc8886789f113a2b349e45f5185fdf3e7  2014_Targa_Sixty_Six/20140222_01_01_03_250lm.csv
07b5abb8890984c374b6712a9bc28d64110419c39e10be2c4f1308207f95d2b1  2014_Targa_Sixty_Six/20140222_02_01_03_250lm.csv
```

## processed/

`python preprocess.py`, in the `data` environment, writes eighteen numeric-only CSVs, without a timestamp column, sampled at 20 Hz:

| column | quantity | unit |
|---|---|---|
| `handwheelAngle` | steering wheel angle | ° |
| `throttle` | throttle position | % |
| `brake` | brake position | % |
| `vxCG` | longitudinal velocity at the centre of gravity | m/s |
| `axCG` | longitudinal acceleration | m/s² |
| `ayCG` | lateral acceleration | m/s² |
| `yawRate` | yaw rate | °/s |
| `vyCG` | lateral velocity | m/s |

The five vehicle states are the set that kinematic lateral-velocity observers solve from
(Farrelly & Wellstead, 1996); handwheel angle, throttle and brake are the driver inputs that
excite them. Units are those of the corresponding columns in the source database.

File names follow the source convention with a segment suffix appended,
`<date>_<session>_<outing>_<driver>_<vehicle>_seg<n>.csv`, for example
`20130810_01_01_01_grandsport_seg11.csv`:

- `<date>` — recording date, `YYYYMMDD`
- `<session>`, `<outing>` — session and outing index within the date
- `<driver>` — participant number: 1 and 2 drove at Monterey, 3 at both Targa events
- `<vehicle>` — `grandsport` (1963 Chevrolet Corvette Grand Sport) or `250lm` (1965 Ferrari 250 LM)
- `seg<n>` — which contiguous interval of the outing this recording is, counted over all of the
  outing's intervals, above and below the speed threshold alike; added by the preprocessing, not
  part of the source name

Lengths vary by recording, from 4942 to 28544 steps (255,316 in total). The `brake` channel sits
at exactly zero for 23.5% to 99.4% of the samples depending on the recording; its
near-degenerate marginal is why it is excluded from the aggregate reported for this test case.

The Revs test case of the paper uses three of the eighteen, one per event — each serving in
turn as the current recording with reference contexts drawn from the other two, so the two
always come from different outings and different events, possibly from different cars:

```
20130223_01_02_03_grandsport_seg1.csv    9833 steps
20130817_02_01_02_grandsport_seg11.csv  27359 steps
20140222_02_01_03_250lm_seg1.csv        10321 steps
```

The Revs-all variant uses all eighteen, each in turn as the current recording with reference
contexts drawn from the other seventeen.

## Provenance

`preprocess.py` runs the vendored fork of MuViS (Brandt et al., 2026) under `muvis/` at the
repository root on each event, which:

1. resamples each outing to 20 Hz by keeping, per channel, the first value in every 50 ms bin;
2. excludes four outings, as MuViS does, leaving 18 of the 22:
   `20130817_01_01_02_grandsport`, `20140221_02_01_03_250lm`, `20140221_03_01_03_250lm`,
   `20140221_04_01_03_250lm`;
3. retains only contiguous intervals with longitudinal velocity `vxCG` ≥ 3 m/s, low-speed data
   being unreliable — when `vxCG` is small, measurement noise in `vyCG` dominates and the
   relations between the channels stop holding stably;
4. keeps each retained interval whole as one recording, rather than cutting it into short
   windows, since nowcasting needs long contexts;
5. discards intervals shorter than 1500 steps (75 s), so every recording can supply a
   1200-step reference context; this keeps 94.7% of the samples with `vxCG` ≥ 3 m/s;
6. retains the eight channels above.

Steps 4 to 6 are where the fork departs from MuViS itself; [`muvis/README.md`](../../../muvis/README.md)
says what it keeps and what it changes. Run on the sources above, it reproduces the tracked files
byte for byte.

## Licence

The source database is licensed under the [Open Data Commons Attribution License
v1.0](https://opendatacommons.org/licenses/by/1-0/) (ODC-By), as each of the three Stanford Digital
Repository records states. The files under `processed/` are a derivative database of it --
resampled to 20 Hz, restricted to the retained intervals and channels, and cut into one file per
interval -- and are conveyed under the same licence, not under the licence at the repository root;
see `LICENSE` in this directory. Work that uses them should carry the notice "Contains
information from the Revs Program Vehicle Dynamics Database, which is made available under the ODC
Attribution License" and cite the records:

- Kegelman, Harbott, Gerdes. *2013 Targa Sixty-Six.* Stanford Digital Repository. http://purl.stanford.edu/yf219gg2055
- Kegelman, Harbott, Gerdes. *2013 Monterey Motorsports Reunion.* Stanford Digital Repository. http://purl.stanford.edu/tt103jr6546
- Kegelman, Harbott, Gerdes. *2014 Targa Sixty-Six.* Stanford Digital Repository. http://purl.stanford.edu/hd122pw0365

## References

- Kegelman, Harbott, Gerdes. *Insights into vehicle trajectories at the handling limits: analysing open data from race car drivers.* Vehicle System Dynamics 55(2):191–207, 2017.
- Kegelman, Gerdes. *Revs Vehicle Dynamics Database.* Stanford Digital Repository.
- Brandt et al. *MuViS: Multimodal virtual sensing benchmark.* arXiv:2603.24602, 2026.
- Farrelly, Wellstead. *Estimation of vehicle lateral velocity.* IEEE Conf. on Control Applications, pp. 552–557, 1996.
