#!/bin/bash
# Every reported Noise Test run for moirai1: the contemporaneous test, each bound of
# the lagged sweep, and the offset test, that the registry lists for it. Conda environment: uni2ts.
# Usage: bash experiments/scripts/noise_test/moirai1.sh [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.noise_test.run --model moirai1 "$@"
