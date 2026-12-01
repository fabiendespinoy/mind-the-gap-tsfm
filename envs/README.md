# Environments

The models have incompatible dependencies, so each gets an environment of its own, and nothing is
ever installed across them. Each file pins the versions the reported runs used for the packages
that can change a number — python, torch, the model's own package, and numpy and pandas — and
leaves the rest to the solver.

| file | environment | runs |
|---|---|---|
| `chronos2.yml` | `chronos2` | Chronos-2: nowcasting, every Noise Test variant, X-mind preemption |
| `chronos2-train.yml` | `chronos2-train` | continued pretraining, all four variants; steps 2-4 of the continued-pretraining data preparation |
| `tabpfn.yml` | `tabpfn` | TabPFN-TS-3, both configurations |
| `tirex2.yml` | `tirex2` | TiRex-2 |
| `toto2.yml` | `toto2` | Toto-2 (2.5b), the offset test alone |
| `tsicl.yml` | `tsicl` | TS-ICL, forecast and impute |
| `uni2ts.yml` | `uni2ts` | Moirai-1 (large) |
| `kernelsynth.yml` | `kernelsynth` | the KernelSynth draw, step 1 of the continued-pretraining data preparation |
| `data.yml` | `data` | the test cases' preprocessing, `preprocess.py` in each of `data/test/*/` |
| `fevbench.yml` | `fevbench` | fev-bench, Chronos-2 zero-shot and the four CPT variants |

Each run script names the environment it needs in its header. The oracle-context probe is the one
exception: it runs each model in that model's own environment.

Scoring and the modules in `paper/` have no environment of their own: they need numpy, pandas and
matplotlib and no model at all, so they run in whichever environment produced the results. The
manuscript's figures were drawn under matplotlib 3.10.8, in `chronos2`.

```
conda env create -f envs/<file>
conda activate <environment>
```

Two of them take an additional command, run from the repository root: `chronos2-train` and
`toto2`.

```
conda env create -f envs/chronos2-train.yml
conda activate chronos2-train
pip install -e "./chronos2[extras,test,dev]"
```

Its torch is a CUDA 12.1 build, the one the reported checkpoints were trained with. On a newer GPU
it may not run; a later torch then works, but the checkpoint is no longer expected to match the
reported one bit for bit.

```
conda env create -f envs/toto2.yml
conda activate toto2
pip install --no-deps "toto-2 @ git+https://github.com/DataDog/toto.git@c5dab989dfa06c97d515a290bb696911c7fddd2b#subdirectory=toto2"
```
