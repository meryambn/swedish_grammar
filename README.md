# Swedish grammaticality scorer

Scores Swedish text from 0 (ungrammatical) to 1 (well-formed). Built for the AI Sweden master's thesis selection task.

**Final model:** Swedish/Nordic ELECTRA-small (22M parameters) fine-tuned on real learner errors (DaLAJ) plus
rule-based synthetic errors whose lengths match the correct texts (experiment E3-len, seed 15).
Hugging Face model: TODO · dataset: TODO

| 3-seed mean, Spearman (ROC-AUC) | toy test (120) | toy train (478) | dev, DaLAJ (4,651) |
|---|---|---|---|
| E0 starter baseline | 0.528 (0.783) | — | 0.523 (0.802) |
| E2 fine-tuned on DaLAJ | 0.754 ± 0.017 (0.917) | 0.751 ± 0.001 (0.938) | 0.730 ± 0.006 (0.921) |
| **E3-len + synthetic errors (final)** | **0.800 ± 0.011 (0.948)** | **0.785 ± 0.011 (0.961)** | 0.722 ± 0.001 (0.917) |

Speed (`predict.py`, including model loading): 120 toy texts in 5.6 s on a laptop CPU (~1,300 texts/min);
on 4,651 texts, ~17,000 texts/min on CPU and ~41,000 on GPU (RTX 2000 Ada laptop, fp16).

## Setup

Python 3.12 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # GPU: add --extra-index-url https://download.pytorch.org/whl/cu128
```

## Predict

```bash
python predict.py --input test.jsonl --output scores.jsonl      # optional: --model <folder or HF id>
```

Each input line is `{"id": ..., "text": ...}`; each output line is `{"id": ..., "score": float in [0, 1]}`.

## Reproduce

```bash
python -m data.download                       # starter toy data (pinned commit), DaLAJ, ScaLA
python -m experiments.analyze_toy_data        # toy error types + score scale -> results/toy_error_distribution.json
python -m data.build_dataset                  # DaLAJ pairs -> data/out/{train,dev,test}.jsonl
python -m data.build_synthetic --weights uniform --split train --n 15000 --length-match   # synthetic errors
python -m data.build_synthetic --weights uniform --split dev --n 2000 --with-sources      # synthetic dev (diagnostic)
bash experiments/run.sh nordic_e3len_s15      # train + score all evaluation sets (~4 min on a laptop GPU)
python -m pytest tests                        # unit tests for the error rules and the metrics
```

Runs are deterministic: an exact rerun with the same config gave byte-identical predictions.
Configs are in `configs/`, one per run; `configs/archive_modernbert/` holds the first round of experiments.

## Data

- **DaLAJ-GED** (Språkbanken, SuperLim 2.0, CC BY 4.0): Swedish learner sentences with one marked error each.
  We rebuild each corrected sentence from the error span and pair it with its erroneous version, but only
  when the rebuilt text is one of DaLAJ's own correct sentences (~79%). Official train/dev/test splits.
- **Synthetic errors** (`data/corrupt.py`): 10 word-pattern rules (17 patterns), one per toy-data error type,
  that put an error into a correct DaLAJ sentence, e.g. *kan spela → kan spelar*, *ett stort hus → ett stor hus*,
  *Idag går jag → Idag jag går*, *väntar på → väntar för*. 1, 2 or 3 errors per text in the toy data's
  proportions (77 / 19 / 3%). They cover 93% of toy error types (not: plural, lexical, garbled).
  `--length-match` samples them so they are as long as the correct texts (13.1 vs 13.0 words; without it 16.4,
  because long sentences offer more places for an error).
- **Scores** follow the toy data: mean toy score for 0 / 1 / 2 / 3 errors = 0.953 / 0.393 / 0.224 / 0.094.
- **Groups:** a correct text and its corrupted copies share a `group` and always stay in one split; all texts
  get the same spacing normalisation (`data/text_utils.py`), also at prediction time.
- Used in experiments only: **ScaLA** (Alexandra Institute, CC BY-SA 4.0; Swedish/Danish/Norwegian treebank
  sentences with a deleted word or two swapped neighbours; twins recovered by word matching) and
  **round-trip translations** (Swedish → English → Swedish with OPUS-MT, Apache-2.0).

## Experiments

All with Nordic ELECTRA-small (`jonfd/electra-small-nordic`, CC BY 4.0) and the same settings; dev is used
only to pick the best checkpoint. Toy train is never trained on, but its error-type list guided the rules,
so **toy test is the cleanest estimate**. Spearman (ROC-AUC):

| ID | Training data | Seeds | Toy test | Toy train | Dev |
|---|---|---|---|---|---|
| E2 | DaLAJ | 3 | 0.754 (0.917) | 0.751 (0.938) | 0.730 (0.921) |
| E3 | DaLAJ + synthetic errors | 3 | 0.803 (0.947) | 0.780 (0.961) | 0.727 (0.920) |
| **E3-len** | **DaLAJ + length-matched synthetic errors** | 3 | **0.800 (0.948)** | **0.785 (0.961)** | 0.722 (0.917) |
| E5a | E3 + all round-trip translations as poor | 1 | 0.724 (0.895) | 0.749 (0.942) | 0.714 (0.912) |
| E5b | E3 + round-trips the model scores < 0.5 | 1 | 0.787 (0.929) | 0.779 (0.955) | 0.725 (0.919) |
| E7a | E3 + Swedish ScaLA | 1 | 0.798 (0.940) | 0.804 (0.968) | 0.721 (0.916) |
| E7b | E3 + Swedish, Danish, Norwegian ScaLA | 1 | 0.796 (0.942) | 0.783 (0.958) | 0.709 (0.909) |

- **Synthetic errors help on toy-style errors and do not hurt on real learner errors.** E3-len vs E2,
  3 seeds averaged inside a paired bootstrap: toy test +0.046 Spearman (95% CI +0.003 to +0.099), toy train
  +0.034 (+0.010 to +0.059). Pair accuracy on toy train (correct text above its own corrupted copy), 3-seed mean: 94.9% → 97.3%.
- **Length matching** cuts false alarms on correct dev texts of 20+ words from 8.8% (E3) to 7.1% (E2: 6.7%)
  at no cost on the toy sets (dev −0.006).
- **Round-trip translation does not work (E5):** most machine translations are grammatical paraphrases (the
  model scores them 0.815 vs 0.835 for the originals), so labelling them poor is label noise; filtering
  leaves too few (225) to matter.
- **Danish/Norwegian data hurts (E7b vs E7a, toy train and dev):** correct Danish/Norwegian is often incorrect
  Swedish (*den gamle bro*). Swedish ScaLA alone: small, mixed effect (one seed).
- **Rule precision:** a native speaker judged 37/38 sampled rule outputs ungrammatical (97%; an LLM judge,
  ChatGPT: 39/40). The human's miss: *stör dem inte* (subject *dem* is common in everyday Swedish); the
  LLM's miss: *små flickor* (a valid split of *småflickor*; the human was unsure). Both judges flagged one "correct" DaLAJ control sentence (a second native speaker
  disagreed): DaLAJ corrects one error per sentence, so some correct texts may keep a second error. Human–LLM agreement: 41/43 (95%)
  (`results/native_check/`).

**First round (ModernBERT-base, `configs/archive_modernbert/`, `results/archive_modernbert_log.md`).** Same
picture for the synthetic errors (E3 vs E2: toy test 0.818 / 0.779 vs 0.705 over two seeds), and matching the
toy data's error-type proportions (E4) made no difference. But with our settings ModernBERT-base collapsed in
3 of 9 runs, predicting nearly the same score for every text: E7a gave toy-train Spearman 0.23 with seed 13 and
0.77 with seed 14 on identical data, and an exact rerun reproduced the collapse. Adding any data reshuffles the
training order, so single-run comparisons with this model mostly measured luck. We switched to Nordic
ELECTRA-small: it never collapsed, trains in ~3 min, has a clear licence, and its replaced-token-detection
pre-training is close to this task.

## Evaluation tools

```bash
python -m experiments.report --scores runs/nordic/e3len_s15/scores_dev.jsonl --split data/out/dev.jsonl
python -m experiments.compare --split toy_train \
    --a runs/nordic/e2_s1{3,4,5}/scores_toy_train.jsonl \
    --b runs/nordic/e3len_s1{3,4,5}/scores_toy_train.jsonl
python -m experiments.native_check make        # sentences for a human rule-precision check
```

`report` prints the graded metrics with 95% cluster-bootstrap intervals (resampling whole groups, because a
text and its corrupted copy are not independent), Spearman on poor texts only, pair accuracy per error type,
and false alarms by length. `compare` runs a paired bootstrap: both models are scored on the same 1000
resamples; with one file per seed, the difference is averaged over seeds, so the interval covers both
test-set luck and training luck.

## Repository layout

```
predict.py                    the required scoring interface
train.py                      fine-tune the encoder (one YAML config per run in configs/)
metrics.py                    graded metrics + diagnostics + paired bootstrap
data/download.py              fetch starter data (pinned commit), DaLAJ, ScaLA
data/dalaj.py                 load DaLAJ-GED and pair each error with its corrected sentence
data/build_dataset.py         -> data/out/{train,dev,test}.jsonl
data/corrupt.py               rule-based synthetic errors (one rule per error type)
data/build_synthetic.py       -> data/out/synth_*.jsonl
data/build_scala.py           ScaLA -> data/out/scala_*.jsonl (E7)
data/build_roundtrip.py       round-trip translations -> data/out/roundtrip_*.jsonl (E5)
data/error_types.py           map toy-data error descriptions to error types
data/text_utils.py            one spacing convention for all texts
experiments/run.sh            train configs and score them on every evaluation set
experiments/report.py         all metrics for one predictions file
experiments/compare.py        is model B really better than A? (paired bootstrap, multi-seed)
experiments/analyze_toy_data.py   error-type distribution and score scale of the toy data
experiments/native_check.py   sample rule outputs for a human check, and score the answers
experiments/run_e0_baseline.sh    the starter baseline
tests/                        unit tests for the error rules and the metrics
results/                      toy statistics, rule check, first-round log
```
