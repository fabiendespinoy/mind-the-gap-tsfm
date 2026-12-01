# Paper assets

Every module here turns results into something the manuscript uses, and nothing here runs a model
or computes a metric: the numbers come from `experiments/`, and these modules decide only how they
are presented. Each writes into `output/`, which is not tracked.

They need only numpy, pandas and matplotlib, and no model, so they have no environment of their
own: run them in whichever of `envs/` produced the results they read.

Run from the repository root:

```
python -m paper.overview
python -m paper.noise_contemporaneous_table
python -m paper.noise_contemporaneous_example
python -m paper.noise_shift_sweep
python -m paper.noise_offset_table
python -m paper.noise_xmind_preemption
python -m paper.oracle_probe
python -m paper.nowcasting_table
python -m paper.cpt_fevbench
python -m paper.noise_shift_construction
python -m paper.noise_lag_table
python -m paper.noise_xmind_appendix
python -m paper.delimiter_ablation
python -m paper.revs_all_table
```

| Manuscript object | Module | Output |
|---|---|---|
| Figure 1 | `overview.py` | `output/overview.{pdf,png}` |
| Table 1 | `noise_contemporaneous_table.py` | `output/noise_contemporaneous_table.tex` |
| Figure 2 | `noise_contemporaneous_example.py` | `output/noise_contemporaneous_example.{pdf,png}` |
| Figure 3 | `noise_shift_sweep.py` | `output/noise_shift_sweep.{pdf,png}` |
| Table 2 | `noise_offset_table.py` | `output/noise_offset_table.tex` |
| Figure 4 | `noise_xmind_preemption.py` | `output/noise_xmind_preemption.{pdf,png}` |
| Figure 5 | `oracle_probe.py` | `output/oracle_probe.{pdf,png}` |
| Table 3 | `nowcasting_table.py` | `output/nowcasting_table.tex` |
| Figure 6 | `cpt_fevbench.py` | `output/cpt_fevbench.{pdf,png}` |
| Figure 7 | `noise_shift_construction.py` | `output/noise_shift_construction.{pdf,png}` |
| Table 5 | `noise_lag_table.py` | `output/noise_lag_table_full.tex` |
| Figure 8 | `noise_xmind_appendix.py` | `output/noise_xmind_appendix.{pdf,png}` |
| Figure 9 | `delimiter_ablation.py` | `output/delimiter_ablation.{pdf,png}` |
| Table 7 | `revs_all_table.py` | `output/revs_all_table.tex` |
| Figure 10 | `cpt_fevbench.py` | `output/cpt_fevbench_full.{pdf,png}` |
