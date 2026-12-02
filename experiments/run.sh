#!/usr/bin/env bash
# Train one experiment and score it on every evaluation set.
#
#     bash experiments/run.sh nordic_e3_s13 nordic_e3_s14     # runs them one after the other
#
# For each config configs/<name>.yaml writes <output_dir>/best (the model), <output_dir>/train.log and
# <output_dir>/scores_{toy_test,toy_train,dev,test,dev_learner,test_learner,synth_dev}.jsonl.
# Compare runs with experiments/compare.py.
set -euo pipefail
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONIOENCODING=utf-8
if [ -z "${PY:-}" ]; then   # the virtualenv's python: Scripts/ on Windows, bin/ elsewhere
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python; fi
fi

for name in "$@"; do
  cfg=configs/$name.yaml
  out=$($PY -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$cfg")
  mkdir -p "$out"
  echo "== $name: training -> $out"
  $PY train.py --config "$cfg" > "$out/train.log" 2>&1
  tail -1 "$out/train.log"
  for set in toy_test:data/raw/starter/data/test.jsonl toy_train:data/raw/starter/data/train.jsonl \
             dev:data/out/dev.jsonl test:data/out/test.jsonl dev_learner:data/out/dev_learner.jsonl \
             test_learner:data/out/test_learner.jsonl synth_dev:data/out/synth_uniform_dev.jsonl; do
    $PY predict.py --model "$out/best" --input "${set#*:}" --output "$out/scores_${set%%:*}.jsonl" 2>/dev/null
  done
done
