#!/bin/bash
# Every reported Noise Test run for tsicl: the contemporaneous test, each bound of
# the lagged sweep, and the offset test, that the registry lists for it. Conda environment: tsicl.
# Runs both inference modes, forecast and impute.
# Resumable: configurations that already carry a manifest are skipped.
# Usage: bash experiments/scripts/noise_test/tsicl.sh [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.noise_test.run --model tsicl "$@"
