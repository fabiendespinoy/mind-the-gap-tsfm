#!/bin/bash
# Every reported nowcasting run for tabpfn. Conda environment: tabpfn.
# Resumable: configurations that already carry a manifest are skipped.
# Usage: bash experiments/scripts/nowcasting/tabpfn.sh [--cases <case> ...] [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.nowcasting.sweep --model tabpfn "$@"
