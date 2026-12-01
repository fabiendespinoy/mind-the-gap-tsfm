#!/bin/bash
# Every reported Noise Test run for tirex2: the contemporaneous test, each point of
# the distribution-shift and lagged sweeps, the offset test, and the X-mind preemption sweep at
# delta = 1, that the registry lists for it. Conda environment: tirex2.
# No CUDA exports needed: the adapter points the on-demand kernel build at the environment.
# Resumable: configurations that already carry a manifest are skipped.
# Usage: bash experiments/scripts/noise_test/tirex2.sh [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.noise_test.run --model tirex2 "$@"
