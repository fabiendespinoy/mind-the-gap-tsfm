Toyota Motor Europe NV/SA and its affiliates retain all intellectual property and proprietary rights in and to this software, related documentation and any modifications thereto. Any use, reproduction, disclosure or distribution of this software and related documentation without an express license agreement from Toyota Motor Europe NV/SA is strictly prohibited. This does not apply to the third-party code and data listed under [Third-party code and data](#third-party-code-and-data), which are distributed under their own licences.

---

# Mind the Gap: Isolating, Assessing and Improving Cross-Variate In-Context Learning for Multivariate Time-Series Foundation Models

Code and results for the paper.

Three families of experiment, each corresponding to a section of the paper, with a directory of
its own:

| | corresponding section | code |
|---|---|---|
| **Noise Test** | Section 3 | `experiments/noise_test/` |
| **Nowcasting** | Section 4 | `experiments/nowcasting/` |
| **Continued pretraining** | Section 5 | `experiments/training/` |

```
data/        test cases and the synthetic training set
envs/        one conda environment per model; they cannot share one
experiments/ the runners, the registries of reported runs, and the scorers
paper/       the modules that turn results into the manuscript's figures and tables
utils/       protocol constants, the model adapters, metrics, and where results live on disk
chronos2/    vendored fork of chronos-forecasting, for the continued-pretraining switches
muvis/       vendored fork of MuViS, the converters the Revs and Beijing test cases are built with
```

## Reproducing the paper

Commands are run from the repository root, except `preprocess.py`, which runs from anywhere.
The repository is not installed, so any other Python entry point is run as a module
(`python -m paper.overview`), not as a path.

### 1. Environments

See [`envs/README.md`](envs/README.md) for which runs need which environments.

### 2. Data

The test recordings under `data/test/*/processed/` are tracked, so nothing needs fetching. Each
can also be rebuilt byte for byte from its source with `python preprocess.py` in its directory, in
the `data` environment; [Jena](data/test/jena/README.md), [Beijing](data/test/beijing/README.md)
and [Revs](data/test/revs/README.md) name and checksum the raw inputs.

The continued-pretraining set is built by [`data/training/`](data/training/README.md).

The X-mind preemption sweep also reads two real series of Ghoroghchian et al. (2026). The Delaware
River discharge is tracked; the NVDA close is not, because Yahoo Finance does not allow
redistributing it, and is fetched on first use. See
[`data/simpletimebench/README.md`](data/simpletimebench/README.md).

### 3. Runs

One script per model and task, run in the environment the script's header names. Each is
resumable: a configuration that already carries a manifest is skipped, and `--force` redoes it.
Every run writes a `manifest.json` recording its protocol, and the scorers refuse a run whose
manifest disagrees with the protocol in force.

Continued pretraining comes first, because the Chronos-2 nowcasting runs load its checkpoints.
Instead of training, the checkpoints, which will be distributed with the camera-ready version, can
be placed at `checkpoints/<variant>/finetuned-ckpt`.

```
bash experiments/scripts/training/cpt.sh            # all four variants; env chronos2-train
bash experiments/scripts/noise_test/chronos2.sh     # then tabpfn, tsicl, moirai1, tirex2, toto2
bash experiments/scripts/nowcasting/chronos2.sh     # then moirai1, tsicl, tabpfn, tirex2
bash experiments/scripts/nowcasting/oracle_probe.sh --model chronos2   # then tsicl, tirex2
bash experiments/scripts/fevbench/chronos2.sh       # env fevbench; needs the fev checkout below
```

The fev-bench script runs fev's own evaluation script, from a checkout of the fev repository at the
commit the reported scores were produced with:

```
git clone https://github.com/autogluon/fev.git external/fev
git -C external/fev checkout 7c9b78d4e99ae328dafb4c0c08492a213dffdcae
bash experiments/scripts/fevbench/chronos2.sh
```

Predictions go to `results/` and checkpoints to `checkpoints/`; neither is tracked.

Inference loads the released Chronos-2 weights by name, `amazon/chronos-2`, and continued
pretraining starts from them at revision `0f8a440`. The inference runs loaded whichever revision
was current when they ran, which makes no difference: the revisions since the release of Chronos-2 differ only
in the model card, and `model.safetensors` and `config.json` are the same at every one of them.

### 4. Scores

```
python -m experiments.noise_test.score contemporaneous   # or shift, lag, offset, xmind
python -m experiments.nowcasting.table
python -m data.fevbench.read
```

These load no model, so they run in any environment.

### 5. The manuscript's figures and tables

```
python -m paper.overview
```

and the rest, listed with their outputs in [`paper/README.md`](paper/README.md). They write into
`paper/output/`, read only what `experiments/` produced, and compute no metric of their own.

## Limits

The one step that cannot be repeated is the KernelSynth draw, step 1 of the continued-pretraining
set, which was left unseeded. Its output will be distributed, and steps 3 and 4 rebuild the training
set from it; see [`data/training/README.md`](data/training/README.md).

## Cost

A GPU is assumed. Times were measured on one **NVIDIA RTX A5000 Laptop GPU (16 GB)**, except
continued pretraining, which ran on an **NVIDIA L4**.

- Noise Test: about 30 minutes over all six environments.
- Continued pretraining: about 2.6 h per run. Building its data is CPU-only, but peaks at about
  17 GB of memory.
- **Nowcasting: about 130 GPU-hours** for the 199 reported runs, more than half of it Moirai-1:

| model | runs | windows | hours | windows/s |
|---|---|---|---|---|
| Moirai-1 (large) | 20 | 136,768 | 71 | 0.6 |
| TabPFN-TS-3 | 13 | 242,864 | 26 | 2.6 |
| Chronos-2 | 88 | 1,318,640 | 16 | 22 |
| TS-ICL | 52 | 971,456 | 13 | 22 |
| TiRex-2 | 26 | 485,728 | 4 | 33 |

`experiments.nowcasting.runs.reported_jobs` lists every configuration, and the sweep can be run in
pieces with `--cases`. Scoring and the `paper/` modules are quick, except `paper.revs_all_table`,
which replays about 127,000 windows to recover its baselines.

## Third-party code and data

Code included in this repository, under its own licence:

| directory | origin | licence |
|---|---|---|
| `chronos2/` | [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) at commit `6d68ed7` (Ansari et al., 2024, 2025); four files modified, each marked | Apache-2.0, `chronos2/LICENSE` and `chronos2/NOTICE` |
| `muvis/` | [MuViS](https://github.com/noah-puetz/MuViS) at commit `b9394f4` (Brandt et al., 2026), trimmed to two converters; changes marked `fork:` | MIT, `muvis/LICENSE` |

The KernelSynth prior that `data/training/` draws from is the one in
`chronos2/scripts/kernel-synth.py`, imported rather than copied.

Data included in processed form, under the source's licence rather than the one at the repository
root. Each directory under `data/test/` carries its own `LICENSE`, and each README gives the source,
the changes made and the citations:

| data | source | licence | README |
|---|---|---|---|
| Jena climate | Max Planck Institute for Biogeochemistry weather station | CC BY 4.0 | [`data/test/jena/`](data/test/jena/README.md) |
| Revs | Revs Program Vehicle Dynamics Database, Stanford Digital Repository (Kegelman et al., 2017) | ODC-By 1.0 | [`data/test/revs/`](data/test/revs/README.md) |
| Beijing | Beijing Multi-Site Air Quality (Zhang et al., 2017), as reformulated in the TSER archive (Tan et al., 2020) | CC BY 4.0 | [`data/test/beijing/`](data/test/beijing/README.md) |
| Delaware River | USGS National Water Information System | public domain | [`data/simpletimebench/`](data/simpletimebench/README.md) |

