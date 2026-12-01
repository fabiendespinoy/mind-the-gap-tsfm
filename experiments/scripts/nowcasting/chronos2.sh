#!/bin/bash
# Every reported nowcasting run for chronos2. Conda environment: chronos2.
# Resumable: configurations that already carry a manifest are skipped.
# Usage: bash experiments/scripts/nowcasting/chronos2.sh [--cases <case> ...] [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.nowcasting.sweep --model chronos2 "$@"
