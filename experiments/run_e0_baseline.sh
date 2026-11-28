#!/usr/bin/env bash
# E0: the assignment's starter baseline (frozen ModernBERT-large embeddings + SVR), run unchanged.
# Trains on the toy train set, then scores the toy test set with the starter's evaluate.py
# (Spearman, ROC-AUC, samples/min) and with our full report (confidence intervals etc.).
#
#   bash experiments/run_e0_baseline.sh
set -euo pipefail
ROOT=$(pwd)
STARTER=data/raw/starter
mkdir -p runs/e0

(cd "$STARTER" && python train.py)
python "$STARTER/evaluate.py" --repo "$STARTER" \
  --input "$STARTER/data/test.jsonl" --labels "$STARTER/data/test_labels.jsonl" \
  --output "$ROOT/runs/e0/scores_toy_test.jsonl"
python -m experiments.report --scores runs/e0/scores_toy_test.jsonl --split toy_test --name "E0 starter baseline"

# Our dev set (DaLAJ dev pairs; needs `python -m data.build_dataset` first)
(cd "$STARTER" && python predict.py --input "$ROOT/data/out/dev.jsonl" --output "$ROOT/runs/e0/scores_dev.jsonl")
python -m experiments.report --scores runs/e0/scores_dev.jsonl --split data/out/dev.jsonl --name "E0 starter baseline"
