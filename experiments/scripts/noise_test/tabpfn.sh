#!/bin/bash
# Every reported Noise Test run for tabpfn: the contemporaneous test, and each point of the
# distribution-shift and lagged sweeps, and the offset test, that the registry lists for it. Conda environment: tabpfn.
# Usage: bash experiments/scripts/noise_test/tabpfn.sh [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.noise_test.run --model tabpfn "$@"
