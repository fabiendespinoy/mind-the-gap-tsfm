#!/bin/bash
# fev-bench task-level scores for Chronos-2: zero-shot and the four continued-pretraining variants,
# each with and without cross-learning. Conda environment: fevbench.
#
# fev's evaluation script and Chronos-2 adapter live in its repository rather than its package, so
# this needs a checkout of fev at the commit the reported scores were produced with, by default at
# external/fev (untracked); set FEV, absolute or relative to the repository root, to use another:
#     git clone https://github.com/autogluon/fev.git external/fev
#     git -C external/fev checkout 7c9b78d4e99ae328dafb4c0c08492a213dffdcae
# The benchmark definition is read from that same commit. The adapter's defaults apply: batch size
# 100, float32, on CUDA.
#
# Writes results/fevbench/chronos2-<variant>-<setting>.csv, named and labelled as data/fevbench/
# tracks them. A variant whose checkpoint is not under checkpoints/ is skipped; an existing output is
# skipped unless --force is given.
#
# Usage: bash experiments/scripts/fevbench/chronos2.sh [--force] [<variant> ...]
#        variants: zero-shot cpt-full cpt-full-distill cpt-targeted cpt-targeted-distill (default: all)
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
ROOT=$(pwd)

FEV_COMMIT=7c9b78d4e99ae328dafb4c0c08492a213dffdcae
TASKS=https://raw.githubusercontent.com/autogluon/fev/$FEV_COMMIT/benchmarks/fev_bench/tasks.yaml

FEV=${FEV:-external/fev}
if [ "$(git -C "$FEV" rev-parse HEAD 2>/dev/null)" != "$FEV_COMMIT" ]; then
  echo "$FEV is not a checkout of fev at $FEV_COMMIT; the header of $0 gives the two commands" >&2
  exit 1
fi
EVALUATE=$(cd "$FEV" && pwd)/models/evaluate.py

FORCE=0
VARIANTS=()
for arg in "$@"; do
  if [ "$arg" = --force ]; then FORCE=1; else VARIANTS+=("$arg"); fi
done
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(zero-shot cpt-full cpt-full-distill cpt-targeted cpt-targeted-distill)

OUT=$ROOT/results/fevbench
mkdir -p "$OUT"

for VARIANT in "${VARIANTS[@]}"; do
  if [ "$VARIANT" = zero-shot ]; then
    CKPT=amazon/chronos-2
  else
    CKPT=$ROOT/checkpoints/$VARIANT/finetuned-ckpt
    if [ ! -d "$CKPT" ]; then
      echo "skipped: $VARIANT, no checkpoint at $CKPT"
      continue
    fi
  fi

  for SETTING in cross nocross; do
    [ "$SETTING" = cross ] && CROSS=true || CROSS=false
    NAME=chronos2-$VARIANT-$SETTING
    if [ -f "$OUT/$NAME.csv" ] && [ $FORCE -eq 0 ]; then
      echo "skipped: $NAME, already in $OUT"
      continue
    fi
    # evaluate.py writes <name>.csv into the working directory; -d runs it in this environment
    # rather than in the ephemeral one it would otherwise build from the adapter's requirements.
    (cd "$OUT" && python -u "$EVALUATE" -m chronos-2 -b "$TASKS" -n "$NAME" -d \
      -k '{"model_path": "'"$CKPT"'", "cross_learning": '"$CROSS"'}')
  done
done
