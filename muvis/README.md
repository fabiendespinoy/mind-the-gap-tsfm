> **This is a vendored fork, not the upstream repository.**
>
> A trimmed copy of [MuViS](https://github.com/noah-puetz/MuViS) (Brandt et al., 2026) at commit
> `b9394f4`, 16 March 2026, copied in as plain files, with no `.git` and not as a submodule. It
> holds the two converters the Revs and Beijing test cases are built with, and nothing else.

MuViS turns each of its datasets into fixed-length windows paired with a scalar target, written as
`.ts` files. Nowcasting needs whole recordings rather than windows, so the fork keeps upstream's
reading and cleaning and changes what is written:

| converter | upstream writes | the fork writes |
|---|---|---|
| `REVSConverter` | 20-step windows of every interval with `vxCG` ≥ 3 m/s, each with the `vyCG` at its last step | each such interval of at least 1500 steps whole, as one CSV of eight channels |
| `BeijingPMQualityConverter` | the cleaned windows, re-serialised as `.ts` | the same windows as a pickled DataFrame and a label array |

Everything upstream does before writing is unchanged: for Revs the resampling to 20 Hz, the four
excluded outings and the speed threshold; for Beijing the per-window linear interpolation of
missing values. `src/muvis/data_utils/converters.py` marks each change `fork:`.

What is kept:

- `src/muvis/data_utils/converters.py` — `BaseConverter` and the two converters. The other
  datasets' converters, upstream's windowing and its `.ts` writing are dropped.
- `src/muvis/utils/ts.py` — the `.ts` reader, `load_from_tsfile_to_dataframe`, which upstream
  adapted from sktime. The writers are dropped, and the one sktime helper the reader calls is
  copied in, so the fork needs pandas, numpy and tqdm and no sktime.
- `LICENSE` — upstream's, unchanged.

The fork is not installed. The preprocessing scripts that use it, `data/test/revs/preprocess.py`
and `data/test/beijing/preprocess.py`, put `muvis/src` on the import path themselves, and run in
the `data` environment (`envs/data.yml`), under which both reproduce the tracked recordings byte
for byte.

Anything about this copy belongs in this repository's issues, not upstream's.
