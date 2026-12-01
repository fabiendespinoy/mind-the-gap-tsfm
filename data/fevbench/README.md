# fev-bench

Task-level scores for the Chronos-2 variants on
[fev-bench](https://huggingface.co/spaces/autogluon/fev-bench). They can be reproduced with

```
git clone https://github.com/autogluon/fev.git external/fev
git -C external/fev checkout 7c9b78d4e99ae328dafb4c0c08492a213dffdcae
bash experiments/scripts/fevbench/chronos2.sh
```

from the repository root, in the `fevbench` environment. The script runs fev's own evaluation
script and Chronos-2 adapter from that checkout, on the benchmark definition of the same commit,
and refuses a checkout at any other commit. It writes to `results/fevbench/`; `read.py` reads the
files tracked here, so a rerun should be scored by copying its results over the tracked files.

## The files

One CSV per run: 100 rows, one per benchmark task, with the task's full specification and the
metrics it was scored on (`MASE`, `WAPE`, `WQL`, and `SQL`, the task's own eval metric). All were
produced with `fev` 0.8.0.

Files are named `<model>-<variant>-<setting>.csv`, the variant being the one the checkpoint is
named by in `experiments/training/runs.py`, plus `zero-shot` for the released weights.

| file | run |
|---|---|
| `seasonal-naive.csv` | the baseline every skill score is taken against: fev's own published result, `benchmarks/fev_bench/results/seasonal_naive.csv` at that commit |
| `chronos2-zero-shot-<setting>.csv` | Chronos-2 as released |
| `chronos2-cpt-full-<setting>.csv` | continued pretraining, neither ingredient |
| `chronos2-cpt-full-distill-<setting>.csv` | continued pretraining, distillation alone |
| `chronos2-cpt-targeted-<setting>.csv` | continued pretraining, the targeted freeze alone — the reported model |
| `chronos2-cpt-targeted-distill-<setting>.csv` | continued pretraining, both ingredients |

`<setting>` is the cross-learning setting: `cross` or `nocross`.

Chronos-2 as released scores 0.3550 here with cross-learning (`python -m data.fevbench.read`),
against the 0.355 on the fev-bench leaderboard.
