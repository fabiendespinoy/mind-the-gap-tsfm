#!/bin/bash
# Every reported nowcasting run for moirai1. Conda environment: uni2ts.
# Resumable: configurations that already carry a manifest are skipped.
# Usage: bash experiments/scripts/nowcasting/moirai1.sh [--cases <case> ...] [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.nowcasting.sweep --model moirai1 "$@"
