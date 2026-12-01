# Continued pretraining

The synthetic training set of the continued-pretraining experiment: independent series drawn from
the KernelSynth Gaussian-process prior (Ansari et al., 2024), coupled in pairs by a random
dependency DAG from `utils/dag.py`, and assembled into nowcasting instances. Each pair yields two
instances, one per direction, so the cross-variate relation is shared between reference and current
context while the realisation is not. The paper's appendix on continued pretraining describes the
construction.

## Building it

| step | module | writes | environment |
|---|---|---|---|
| 1 | `kernelsynth.py` | `raw/synthetic.csv`, the base series | `kernelsynth` |
| 2 | `reshape.py` | `processed/synthetic.npy`, grouped into samples | `chronos2-train` |
| 3 | `dataset.py` | `processed/synthetic_multivariatised.npy`, coupled by the DAGs | `chronos2-train` |
| 4 | `dataset.py` | `processed/synthetic_multivariatised.pt`, the training instances | `chronos2-train` |

Likewise `synthetic_val*` for the validation split.

**Step 1 cannot be repeated**: the reported base series were drawn unseeded. Its output, as step 2's
`synthetic.npy` and `synthetic_val.npy`, will be distributed. With those two files in `processed/`,
steps 3 and 4 rebuild the training set from them:

```
python -m data.training.dataset --split all
```

Each step is skipped when its output already exists, so step 2 is skipped here; do not pass
`--force`, which would rerun step 2 and look for the CSVs. The run takes about a minute but needs
**about 17 GB of memory** at peak, and writes a further 5.2 GB.

Step 1 can still be run: it draws from the same prior, seeded and so repeatably, but gives
different data from the reported draw.

```
python -m data.training.kernelsynth --output data/training/raw/synthetic.csv     --samples 16384
python -m data.training.kernelsynth --output data/training/raw/synthetic_val.csv --samples 2048
```

## References

- Ansari et al. *Chronos: learning the language of time series.* TMLR, 2024.
