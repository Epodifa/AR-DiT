#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/run_80gb.sh TRAIN_CACHE EVAL_SET OUTPUT [extra aoe-dit options]" >&2
  exit 2
fi
aoe_train_cache="$1"
aoe_eval_set="$2"
aoe_output="$3"
shift 3
exec aoe-dit experiment --profile 80gb --assets "${AOE_ASSETS:-assets}" \
  --train-cache "$aoe_train_cache" --eval-set "$aoe_eval_set" --output "$aoe_output" "$@"
