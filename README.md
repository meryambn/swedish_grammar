# Swedish grammaticality scorer

Scores Swedish text from 0 (ungrammatical) to 1 (well-formed). Built for the AI Sweden master's thesis selection task.

- **Model:** [mimibn/swedish-grammar-kbbert](https://huggingface.co/mimibn/swedish-grammar-kbbert) (KB-BERT, 125M parameters)
- **Data:** [mimibn/swedish-grammaticality-data](https://huggingface.co/datasets/mimibn/swedish-grammaticality-data)
- **Paper:** [paper/paper.pdf](paper/paper.pdf) · **All experiments:** [EXPERIMENTS.md](EXPERIMENTS.md)

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv                # Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt     # GPU: add --extra-index-url https://download.pytorch.org/whl/cu128
python predict.py --input test.jsonl --output scores.jsonl
```

Each input line is `{"id": ..., "text": ...}`; each output line is `{"id": ..., "score": float in [0, 1]}`. The first
run downloads the model (~250 MB) at a pinned revision. Texts are cut at 256 tokens; empty texts score 0.

## Results

| Spearman (ROC-AUC) | toy test (120) | DaLAJ test (4,335) | its learner sentences (2,742) |
|---|---|---|---|
| Starter baseline | 0.528 (0.783) | 0.520 (0.800) | 0.350 (0.744) |
| **Submitted model** (M6 in the paper: E11 + toy stage, seed 15) | **0.864 (0.980)** | **0.761 (0.939)** | **0.537 (0.875)** |
| Same recipe, mean of 3 seeds | 0.872 (0.979) | 0.755 (0.936) | 0.531 (0.871) |

With 120 texts, toy-test differences below ~0.03 may be noise. The toy test was never trained on, but it influenced
development, so it is not an untouched holdout ([EXPERIMENTS.md](EXPERIMENTS.md)).

| Speed, whole `predict.py` run, model already downloaded | 120 texts | 4,335 texts |
|---|---|---|
| CPU (float32) | 2.9 s | 45 s |
| GPU (float16) | 2.2 s | 3.6 s |

Laptop: Intel Core Ultra 9 185H, RTX 2000 Ada, plugged in; measured with E10, which has the same architecture and size
(`python -m experiments.speed`). Timings vary between sessions: 38–116 s for 4,335 texts on CPU. On battery, E11 takes
5.5 s and the starter baseline 22 s for 120 texts; the baseline's best time here is 10.2 s.

## How it works

KB-BERT is fine-tuned as a regressor (one output, mean squared error) in two stages:

1. **Real and synthetic errors:** DaLAJ-GED (35,125 texts) plus 16,448 correct sentences broken by word-pattern rules
   (`data/corrupt.py`), with lengths matched to the correct texts.
2. **Toy stage:** 5 epochs on the task's 478 toy training examples.

`bert_scorer.py` runs BERT in plain PyTorch. It gives the same scores as `transformers` (tested) and starts faster.

## Reproduce

```bash
python -m data.download                       # toy data (pinned commit), DaLAJ (checksum), ScaLA
python -m experiments.analyze_toy_data        # error types and score scale of the toy data
python -m data.build_dataset                  # DaLAJ -> data/out/{train,dev,test}.jsonl
python -m data.build_synthetic --weights uniform --split train --n 15000 --length-match             # 10 rules
python -m data.build_synthetic --weights uniform --split train --n 1500 --length-match --clean-new  # 6 new rules
python -m data.build_synthetic --weights uniform --split dev --n 2000 --with-sources                # diagnostic set
python -m experiments.toy_cv folds            # toy train -> 5 group folds + all 478 texts
bash experiments/run.sh nordic_e11_s15        # stage 1 (5-6 min on a laptop GPU)
bash experiments/run.sh nordic_e11_toy_s15    # stage 2 (~10 s) = submitted model
python -m experiments.summary                 # results table
python -m pytest tests
```

Seeds and dependency versions are pinned; every run has a config in `configs/`. Training the submitted model again with
seed 15 on the same laptop gave identical weights and toy-test scores; other hardware may give small differences.

## Layout

```
predict.py, bert_scorer.py    scoring interface and fast BERT
train.py                      fine-tuning, one YAML config per run
metrics.py                    Spearman, ROC-AUC, diagnostics, paired bootstrap
data/                         download, build and corrupt the data
experiments/                  run, compare, cross-validate and time models
configs/                      one file per run (archive_modernbert/: first round)
tests/                        rules, metrics, bert_scorer vs transformers
paper/, results/              paper; toy statistics, rule check
```

## Licence

Code: MIT ([LICENSE](LICENSE)). Data and model: see their Hugging Face pages.
