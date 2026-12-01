#!/bin/bash
# Every reported nowcasting run for tirex2. Conda environment: tirex2.
# No CUDA exports needed: the adapter points the on-demand kernel build at the environment.
# Resumable: configurations that already carry a manifest are skipped.
# Usage: bash experiments/scripts/nowcasting/tirex2.sh [--cases <case> ...] [--force]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.nowcasting.sweep --model tirex2 "$@"
