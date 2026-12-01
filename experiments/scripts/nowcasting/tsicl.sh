#!/bin/bash
# Every reported nowcasting run for tsicl. Conda environment: tsicl.
# Resumable: configurations that already carry a manifest are skipped.
# Usage: bash experiments/scripts/nowcasting/tsicl.sh [--cases <case> ...] [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.nowcasting.sweep --model tsicl "$@"
