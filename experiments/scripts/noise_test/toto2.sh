#!/bin/bash
# Every reported run for toto2, which is the offset test alone: it is the one variant the
# manuscript reports this model on. Conda environment: toto2.
# Usage: bash experiments/scripts/noise_test/toto2.sh [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.noise_test.run --model toto2 "$@"
