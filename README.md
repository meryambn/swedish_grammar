# Swedish grammaticality scorer

Scores Swedish text from 0 (ungrammatical) to 1 (well-formed). Built for the AI Sweden master's thesis selection task.

> Work in progress. Sections marked TODO are filled in as experiments finish.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m data.download          # starter toy data + scripts (pinned commit)
```

## Data

```bash
python -m data.build_dataset     # -> data/out/{train,dev,test}.jsonl
```

- **DaLAJ-GED** (Språkbanken, CC BY 4.0): real learner sentences with one error each. We rebuild each
  corrected sentence from the error span and pair it with its erroneous versions, but only when the
  rebuilt text is confirmed among DaLAJ's own correct sentences (~79%). Official train/dev/test splits.
- **Scores** follow the toy data: mean toy score for 0 / 1 / 2 / 3 errors = 0.953 / 0.393 / 0.224 / 0.094.
- **Synthetic errors** (`data/corrupt.py`): 10 word-pattern rules that put one error of a toy-data error type
  into a correct DaLAJ sentence (e.g. *kan spela → kan spelar*, *ett stort hus → ett stor hus*,
  *Idag går jag → Idag jag går*, *väntar på → väntar för*). 1, 2 or 3 errors per text in the toy data's
  proportions (77 / 19 / 3%). Each rule was checked by reading samples; two noisy variants were removed
  (swapping *any* preposition, and dropping *den/det* — both often stay grammatical: *Efter middagen…*, *bästa dagen*).
  Not covered: plural, lexical, garbled (7% of toy errors).

```bash
python -m data.build_synthetic --weights uniform --split train --n 15000                 # E3
python -m data.build_synthetic --weights toy --split train --n 15000                     # E4
python -m data.build_synthetic --weights uniform --split dev --n 2000 --with-sources     # synthetic dev (diagnostic)
python -m pytest tests                                                                  # one test per rule
```

- **ScaLA** (Alexandra Institute, CC BY-SA 4.0; E7): Swedish, Danish and Norwegian treebank sentences broken by
  deleting a word or swapping two neighbours. ScaLA does not store which correct sentence a broken one came
  from; we recover the twin by matching words (~80% found) so both share a group (`python -m data.build_scala`).

## Predict

TODO: `python predict.py --input test.jsonl --output scores.jsonl`

## Evaluation

Graded metrics: Spearman and ROC-AUC, plus samples per minute.
Our extra diagnostics (`metrics.py`):

- **Spearman on poor texts only:** does a text with 1 error score above one with 3?
- **Pair accuracy per error type:** within a group, does the good text score above its own corrupted copy?
- **False alarms by length:** do correct texts of some lengths score too low?
- **95% bootstrap confidence intervals:** resampling whole groups, because a text and its corrupted copy are not independent.

```bash
python -m experiments.analyze_toy_data                                   # error types + score scale of the toy data
python -m experiments.report --scores scores.jsonl --split toy_test      # all metrics for a predictions file
python -m experiments.compare --a runs/e0/scores_dev.jsonl --b runs/e2/scores_dev.jsonl --split data/out/dev.jsonl
```

`compare` runs a **paired cluster bootstrap**: both models are scored on the same 1000 resamples of whole
groups, and it reports the 95% interval of the difference B − A. If the interval excludes 0, the difference
is significant (roughly p < 0.05).

## Experiments

| ID | Experiment | Status |
|---|---|---|
| E0 | Starter baseline: frozen ModernBERT-large embeddings + SVR | done: toy test ρ 0.528 / AUC 0.783; dev ρ 0.523 / AUC 0.802 |
| E1 | Zero-shot language-model score (GPT-SW3-126M) | TODO |
| E2 | Fine-tuned encoder, DaLAJ only | done: toy test ρ 0.705 / AUC 0.872; dev ρ 0.703 / AUC 0.906 (sig. better than E0 on dev) |
| E3 | + synthetic errors, uniform over error types | done: toy test ρ 0.818 / AUC 0.942 (sig. better than E2); dev ρ 0.714 / AUC 0.912 (same as E2); false alarms on long correct texts 28.6% → 13.2% |
| E4 | + synthetic errors, matched to the toy data's error distribution | done: toy test ρ 0.777 / AUC 0.919; toy train ρ 0.744 / AUC 0.932; dev ρ 0.716 / AUC 0.913 — no significant difference from E3 on any set |
| E5 | + round-trip-translation negatives (optional) | TODO |
| E6 | Model size: speed vs. accuracy (optional) | TODO |
| E7 | + Danish/Norwegian acceptability data (optional) | TODO |

Toy **train** (478 texts) is never trained on, only its error-type shares are used (E4), so it serves as a
second, 4× larger toy-style test set: E2 ρ 0.670 / AUC 0.862 → E3 0.736 / 0.932 (sig.) → E4 0.744 / 0.932 (n.s.).

Results are logged in [results/RESULTS.md](results/RESULTS.md).

## Repository layout

```
data/download.py              fetch starter data (pinned commit)
data/error_types.py           map toy-data error descriptions to error types
data/dalaj.py                 load DaLAJ-GED and pair each error with its corrected sentence
data/build_dataset.py         -> data/out/{train,dev,test}.jsonl
data/corrupt.py               rule-based synthetic errors (one rule per error type)
data/build_synthetic.py       -> data/out/synth_{uniform,toy}_{split}.jsonl
train.py                      fine-tune the encoder (config in configs/)
predict.py                    the required scoring interface
metrics.py                    graded metrics + diagnostics
experiments/analyze_toy_data.py   error-type distribution and score scale of the toy data
experiments/report.py         all metrics for one predictions file
experiments/compare.py        is model B really better than A? (paired bootstrap)
tests/                        unit tests for the error rules
results/                      experiment logs
```
