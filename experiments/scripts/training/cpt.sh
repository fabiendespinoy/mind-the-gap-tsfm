#!/bin/bash
# The four reported continued-pretraining runs, in order; about 2.6 h each on one NVIDIA L4.
# Conda environment: chronos2-train, which is not the inference environment; see envs/README.md.
# Usage: bash experiments/scripts/training/cpt.sh [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.training.run --variant all "$@"
