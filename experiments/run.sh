#!/usr/bin/env bash
# Train one experiment and score it on every evaluation set.
#
#     bash experiments/run.sh e7a_scala_sv e7b_scala_nordic      # runs them one after the other
#
# For each config configs/<name>.yaml writes <output_dir>/best (the model), <output_dir>/train.log and
# <output_dir>/scores_{toy_test,toy_train,dev,synth_dev}.jsonl. Compare runs with experiments/compare.py.
set -euo pipefail
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONIOENCODING=utf-8
PY=${PY:-.venv/Scripts/python}

for name in "$@"; do
  cfg=configs/$name.yaml
  out=$($PY -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$cfg")
  mkdir -p "$out"
  echo "== $name: training -> $out"
  $PY train.py --config "$cfg" > "$out/train.log" 2>&1
  tail -1 "$out/train.log"
  for set in toy_test:data/raw/starter/data/test.jsonl toy_train:data/raw/starter/data/train.jsonl \
             dev:data/out/dev.jsonl synth_dev:data/out/synth_uniform_dev.jsonl; do
    $PY predict.py --model "$out/best" --input "${set#*:}" --output "$out/scores_${set%%:*}.jsonl" 2>/dev/null
  done
done
