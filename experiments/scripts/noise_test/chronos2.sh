#!/bin/bash
# Every reported Noise Test run for chronos2: the contemporaneous test, and each point of the
# distribution-shift and lagged sweeps, the offset test, and the X-mind preemption sweeps at
# delta = 16 and 4, that the registry lists for it. Conda environment: chronos2.
# Usage: bash experiments/scripts/noise_test/chronos2.sh [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.noise_test.run --model chronos2 "$@"
