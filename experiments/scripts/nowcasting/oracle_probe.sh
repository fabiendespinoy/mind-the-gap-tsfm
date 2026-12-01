#!/bin/bash
# The oracle-context probe for one model. Conda environment: that model's own
# (chronos2 | tsicl | tirex2), matching the --model argument.
# Usage: bash experiments/scripts/nowcasting/oracle_probe.sh --model chronos2
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
exec python -u -m experiments.nowcasting.oracle_probe "$@"
