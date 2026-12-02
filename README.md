# Swedish grammaticality scorer

Scores Swedish text from 0 (ungrammatical) to 1 (well-formed). Built for the AI Sweden master's thesis selection task.

**Final model:** KB-BERT (125M parameters) fine-tuned in two stages: first on real learner errors (DaLAJ)
plus rule-based synthetic errors whose lengths match the correct texts, then briefly on the task's 478 toy
training examples (experiment E9 + toy stage; seed 14, the best of three on DaLAJ dev).
Hugging Face model: [mimibn/swedish-grammar-kbbert](https://huggingface.co/mimibn/swedish-grammar-kbbert)
· dataset: [mimibn/swedish-grammaticality-data](https://huggingface.co/datasets/mimibn/swedish-grammaticality-data)

| Spearman (ROC-AUC), mean ± sd over 3 seeds | toy test (120) | toy train (478)* | DaLAJ test (4,335) | DaLAJ test, learner sentences (2,742) |
|---|---|---|---|---|
| E0 starter baseline | 0.528 (0.783) | — | 0.520 (0.800) | 0.350 (0.744) |
| E1 ELECTRA-small, DaLAJ | 0.772 ± 0.012 (0.929) | 0.740 ± 0.003 (0.929) | 0.746 ± 0.008 (0.931) | 0.495 ± 0.010 (0.846) |
| E3 ELECTRA-small, + synthetic errors | 0.790 ± 0.019 (0.938) | 0.774 ± 0.007 (0.955) | 0.732 ± 0.002 (0.923) | 0.499 ± 0.003 (0.849) |
| E9 KB-BERT, + synthetic errors | 0.825 ± 0.013 (0.954) | 0.806 ± 0.001 (0.972) | **0.771 ± 0.003 (0.944)** | 0.528 ± 0.004 (0.869) |
| **E9 + toy stage (final)** | **0.855 ± 0.005 (0.961)** | **0.836 (0.982)** | 0.751 ± 0.003 (0.934) | **0.530 ± 0.003 (0.870)** |

\* With the toy stage: 5-fold cross-validation, each text scored by a model trained without it.
The submitted model (seed 14): toy test 0.854 (0.957), DaLAJ test 0.755 (0.936), learner sentences 0.533 (0.872).

In short: synthetic errors help on toy-style errors; a larger Swedish encoder helps everywhere; training
briefly on the toy examples adds about +0.03 on toy-style text and costs about 0.02 on DaLAJ overall (not on
DaLAJ's learner sentences). See [Experiments](#experiments) for why, and for what did not work.

Speed (`predict.py` through the starter's `evaluate.py`, including Python start-up and model loading, model
already downloaded; Intel Core Ultra 9 185H laptop): 120 toy texts in ~3–4 s (~2,000 texts/min); 4,335 texts
in ~50 s on CPU (~5,200 texts/min). Single measurements on one machine, not a controlled benchmark.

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
By default the final model is downloaded from Hugging Face at a pinned revision (once, ~250 MB, into a plain
folder under the Hugging Face cache, so no symlinks are needed on Windows). BERT models are run by
`bert_scorer.py`, a minimal PyTorch implementation that gives the same scores as `transformers` (tested in
`tests/test_bert_scorer.py`) and halves the time for a small input by not importing `transformers`.
The model is trained mostly on single sentences. Longer texts are cut at 256 tokens and empty texts get an
arbitrary score; `predict.py` prints a warning for both.

## Reproduce

```bash
python -m data.download                       # starter toy data (pinned commit), DaLAJ (sha256-checked), ScaLA
python -m experiments.analyze_toy_data        # toy error types + score scale -> results/toy_error_distribution.json
python -m data.build_dataset                  # DaLAJ pairs -> data/out/{train,dev,test}.jsonl, {dev,test}_learner.jsonl
python -m data.build_synthetic --weights uniform --split train --n 15000 --length-match   # synthetic errors
python -m data.build_synthetic --weights uniform --split dev --n 2000 --with-sources      # synthetic dev (diagnostic)
bash experiments/run.sh nordic_e9_kbbert_s14  # stage 1: train + score all evaluation sets (~8 min, laptop GPU)
python -m experiments.toy_cv folds            # toy train -> 5 group folds + all 478 texts (data/out/toy_cv/)
bash experiments/run.sh nordic_e9kbbert_toy_s14   # stage 2 on all toy texts (~10 s) + scoring = final model
python -m experiments.toy_cv run --variant stage2 --seed 14 --base e9kbbert     # the cross-validation
python -m experiments.toy_cv score --variant stage2 --seeds 14 --base e9kbbert
python -m experiments.summary                 # the results table, from runs/nordic
python -m pytest tests                        # unit tests for the error rules and the metrics
```

An exact rerun with the same config gave byte-identical predictions on our machine (local reproducibility; GPU
kernels may differ across hardware). Configs are in `configs/`, one per run; `configs/archive_modernbert/`
holds the first round of experiments.

## Data

- **DaLAJ-GED** (Språkbanken, SuperLim 2.0, CC BY 4.0): each incorrect sentence keeps exactly one error from a
  learner essay, with all other errors corrected; correct sentences are the fully corrected learner sentences
  plus sentences from coursebooks (COCTAILL). We rebuild each corrected sentence from the error span and pair
  it with its incorrect version when the rebuilt text is one of DaLAJ's own correct sentences (~79%).
  Official splits, except that texts and sentence families shared across splits are removed (35 from train,
  2 from dev; test unchanged). `*_learner.jsonl` drops the coursebook sentences.
- **Synthetic errors** (`data/corrupt.py`): 10 word-pattern rules, one per toy-data error type,
  that put an error into a correct DaLAJ train sentence, e.g. *kan spela → kan spelar*, *ett stort hus → ett
  stor hus*, *Idag går jag → Idag jag går*, *väntar på → väntar för*. 1, 2 or 3 errors per text in the toy
  data's proportions (77 / 19 / 3%), never two on the same word. They cover 93% of toy error types (not:
  plural, lexical, garbled). `--length-match` makes them as long as the correct texts (13.2 vs 13.0 words;
  without it 16.4, because long sentences offer more places for an error).
- **Scores** follow the toy data: mean toy score for 0 / 1 / 2 / 3 errors = 0.953 / 0.393 / 0.224 / 0.094.
- **Toy stage** (final model only): the 478 toy training examples with their own human scores, used in a short
  second training stage (`experiments/toy_cv.py`). The toy test is never trained on.
- **Groups:** a correct text and its corrupted copies share a `group`; no text or group occurs in two splits.
  All texts get the same spacing normalisation (`data/text_utils.py`), also at prediction time.
- Used in experiments only: **ScaLA** (Alexandra Institute, CC BY-SA 4.0; Swedish/Danish/Norwegian treebank
  sentences with a deleted word or two swapped neighbours; twins recovered by word matching) and
  **round-trip translations** (Swedish → English → Swedish with OPUS-MT, Apache-2.0).

## Experiments

E1–E8 use Nordic ELECTRA-small (`jonfd/electra-small-nordic`, 22M, CC BY 4.0, learning rate 1e-4); E9 uses
KB-BERT (`KBLab/bert-base-swedish-cased`, 125M, learning rate 3e-5); otherwise the same settings. DaLAJ dev
picks the best checkpoint and the seed. Spearman (ROC-AUC), `python -m experiments.summary`:

| ID | Training data | Seeds | Toy test | Toy train | DaLAJ dev | DaLAJ test | Test, learner only |
|---|---|---|---|---|---|---|---|
| E1 | DaLAJ | 3 | 0.772 (0.929) | 0.740 (0.929) | 0.733 (0.923) | 0.746 (0.931) | 0.495 (0.846) |
| E2 | DaLAJ + synthetic errors | 3 | 0.789 (0.934) | 0.781 (0.960) | 0.727 (0.920) | 0.730 (0.922) | 0.498 (0.848) |
| E3 | DaLAJ + length-matched synthetic errors | 3 | 0.790 (0.938) | 0.774 (0.955) | 0.723 (0.917) | 0.732 (0.923) | 0.499 (0.849) |
| E5a | E2 + all round-trip translations as poor | 1 | 0.791 (0.939) | 0.767 (0.953) | 0.718 (0.915) | 0.724 (0.918) | 0.480 (0.835) |
| E5b | E2 + round-trips the model scores < 0.5 | 1 | 0.808 (0.953) | 0.788 (0.967) | 0.724 (0.918) | 0.732 (0.923) | 0.500 (0.849) |
| E7a | E2 + Swedish ScaLA | 1 | 0.792 (0.941) | 0.777 (0.954) | 0.720 (0.916) | 0.719 (0.915) | 0.486 (0.839) |
| E7b | E2 + Swedish, Danish, Norwegian ScaLA | 1 | 0.790 (0.946) | 0.785 (0.956) | 0.712 (0.911) | 0.716 (0.913) | 0.488 (0.841) |
| E8a | E3 data + toy train ×10 in one stage | 1 | — | 0.799 (0.970)* | — | — | — |
| E8b | E3, then a short stage on toy train | 3 | 0.831 (0.957) | 0.808 (0.968)* | 0.711 (0.910) | 0.720 (0.916) | 0.508 (0.855) |
| E9 | E3 data, KB-BERT | 3 | 0.825 (0.954) | 0.806 (0.972) | 0.761 (0.939) | 0.771 (0.944) | 0.528 (0.869) |
| **E9 + toy** | **E9, then a short stage on toy train (final)** | 3 | **0.855 (0.961)** | **0.836 (0.982)*** | 0.743 (0.929) | 0.751 (0.934) | **0.530 (0.870)** |

\* 5-fold cross-validation on toy train (`experiments/toy_cv.py`): each text is scored by a model trained
without it; folds keep a text and its corrupted copy together.

**How sure are we?** Toy test has only 120 texts and no group ids (so its rows are resampled independently,
although it contains correct/corrupted pairs, which makes its intervals too narrow). It was never trained on
and never used to choose a model, a setting or a seed, but we saw its results throughout, so it is a
development benchmark, not an untouched holdout. Toy train guided the rules (its error-type list) and is
trained on only in the toy stage, where it is evaluated by cross-validation. Paired-bootstrap intervals with
three seeds are conditional on those trained models, not on training randomness: after a ~1% change of the
training data (below), E1's toy-test mean moved from 0.754 to 0.772. Differences below ~0.02–0.03 on toy test,
and all one-seed rows, are not evidence.

- **Synthetic errors (E3 vs E1)**, paired bootstrap averaged over 3 seeds: toy train **+0.034** Spearman
  (95% CI +0.011 to +0.060), toy test +0.017 (−0.023 to +0.063), DaLAJ dev −0.010 (−0.017 to −0.003), DaLAJ
  test −0.013 (−0.019 to −0.008), learner-only test +0.004 (−0.003 to +0.012). Pair accuracy on toy train
  (correct text above its own corrupted copy): 95.4% → 97.0%. Both toy sets improved in both rounds of
  experiments (before and after the data fixes), toy train by +0.034 both times.
- **Why E3 loses on DaLAJ overall but not on learner sentences:** about 72% of DaLAJ's correct texts are
  coursebook sentences, and no coursebook sentence is ever incorrect, so a model can score well partly by
  recognising coursebook style. Synthetic errors are made from those sentences too, which removes that cue.
  On learner sentences alone, where the cue does not exist, E1 and E3 are equal.
- **Length matching (E3 vs E2)** cuts false alarms on correct dev texts of 20+ words from 7.8% to 7.1%
  (E1: 6.4%); everything else is unchanged.
- **Round-trip translation (E5) does not help:** most translations are grammatical paraphrases (the model
  scores them 0.815 vs 0.834 for the originals), so labelling them poor adds label noise; E5a is the worst on
  learner-only test. Filtering (E5b) keeps only 236 texts. Its toy-test 0.808 is one seed.
- **ScaLA (E7) hurts on DaLAJ:** dev and test are lower than E2, most with Danish/Norwegian (E7b), in both
  rounds. Correct Danish/Norwegian is often incorrect Swedish (*den gamle bro*).
- **Rule precision:** on 45 short single-rule sentences (4 per rule + 5 correct controls), a native speaker
  judged 37/38 rule outputs ungrammatical (2 unsure; an LLM judge, ChatGPT: 39/40). Misses: *stör dem inte*
  (subject *dem* is common in everyday Swedish) and *små flickor* (a valid split of *småflickor*); a second
  speaker found *kär hos någon* grammatical but odd. This is a small sample, not a precision estimate for all
  synthetic data. Human–LLM agreement: 41/43. A second full respondent also flagged 4/5 correct controls, so
  their answers are not used (`results/native_check/`).
- **Data fixes after an external review:** we removed the swap *sin/sitt/sina → hans/deras* (it can change
  the referent without breaking grammar: *De satsar på att bredda hans verksamhet*), stopped two errors from
  editing the same word (*sin → sitt → hans* was counted as two errors), and removed texts and sentence
  families shared across DaLAJ splits. All runs above were retrained afterwards.
- **Toy stage (E8):** training briefly on the 478 toy examples (settings fixed in advance: 5 epochs, learning
  rate 2e-5, batch 16, final weights) improves cross-validated toy train by **+0.034** (95% CI +0.024 to
  +0.046, 3 seeds) and toy test by +0.041 (+0.019 to +0.068); it costs −0.012 on DaLAJ dev (−0.016 to −0.009)
  but gains +0.009 on learner-only test (+0.005 to +0.013), so what it loses is mainly the coursebook cue.
  The toy-test spread over seeds drops from ±0.019 to ±0.002. Mixing the toy texts into the main training
  (E8a) works as well (+0.031 on seed 13) but needs a full retraining, so the final recipe uses the short
  second stage (E8b).
- **Larger encoder (E9):** with identical data, KB-BERT beats ELECTRA-small on every set (DaLAJ dev +0.038,
  learner-only test +0.029). With the toy stage on both, KB-BERT is better on DaLAJ dev (+0.033, CI +0.024 to
  +0.042) and learner-only test (+0.022, +0.011 to +0.033); on toy test (+0.024, −0.036 to +0.080) the
  difference is within noise. All 3 KB-BERT seeds trained normally. The cost is speed: on 4,335 texts on CPU
  KB-BERT is ~3.6× slower than ELECTRA-small; on 120 texts the difference is small because start-up dominates.
- **Averaging seeds** (scores of 3 models) adds +0.015 to +0.02 on toy test every time (E3 0.807, E8b 0.846,
  E9 + toy 0.873) but triples the compute and the download, so the submission uses one model. Averaging the
  weights instead ("model soup") gave no gain over one model on DaLAJ dev.

**First round (ModernBERT-base, `configs/archive_modernbert/`, `results/archive_modernbert_log.md`).** Same
direction for the synthetic errors (toy test 0.818 / 0.779 vs 0.705 over two seeds), and matching the toy
data's error-type proportions (E4) made no difference. But with our settings ModernBERT-base collapsed in 3 of
9 runs, predicting nearly the same score for every text: E7a gave toy-train Spearman 0.23 with seed 13 and 0.77
with seed 14 on identical data, and an exact rerun reproduced the collapse. We switched to Nordic ELECTRA-small
(E6): it never collapsed, trains in ~3 min, has a clear licence, and its replaced-token-detection pre-training
is close to this task.

## Limitations

Final model, on sentences that are in none of the training files (correct version → incorrect version):

- **Error types no rule produces are missed or weakly penalised:** comparative with *mer* (*Han är mer ung än
  jag* 0.94; *yngre* 0.97), infinitive for imperative (*Stänga dörren när du går* 0.98; *Stäng* 0.98), tense
  against a time adverb (*I går äter vi pizza* 0.81; *åt* 0.97), word choice (*Han tog ett misstag* 0.84;
  *gjorde* 0.96). Caught: irregular plurals (*två manar* 0.42), prepositions (*intresserad för musik* 0.40),
  reflexives (*tog med honom boken* 0.38), participles (*Butiken är stängt* 0.42), missing formal subject
  (*Snöar ute* 0.40).
- **Long texts:** correct multi-sentence texts get lower scores than short ones (training data are mostly
  single sentences); in cross-validation the worst false alarms on toy train are long texts (e.g. a correct
  two-sentence text at 0.45).
- **Ranking degrees of error is weak:** scores rank texts; a score such as 0.8 has no calibrated absolute
  meaning.
- **Norm vs usage:** the rules follow the written norm (*de*, not subject *dem*), which some native speakers
  accept in everyday Swedish.

## Evaluation tools

```bash
python -m experiments.summary                  # results table (mean ± sd over seeds)
python -m experiments.report --scores runs/nordic/e3_s14/scores_dev.jsonl --split data/out/dev.jsonl
python -m experiments.compare --split toy_train \
    --a runs/nordic/e1_s1{3,4,5}/scores_toy_train.jsonl \
    --b runs/nordic/e3_s1{3,4,5}/scores_toy_train.jsonl
python -m experiments.native_check make        # sentences for a human rule-precision check
```

`report` prints the graded metrics with 95% cluster-bootstrap intervals (resampling whole groups where a
split has them), Spearman on poor texts only, pair accuracy per error type, and false alarms by length.
`compare` runs a paired bootstrap: both models are scored on the same 1000 resamples; with one file per seed,
the difference is averaged over those seeds (the interval is conditional on them).

## Repository layout

```
predict.py                    the required scoring interface
bert_scorer.py                minimal PyTorch BERT used by predict.py (same scores, no transformers import)
train.py                      fine-tune the encoder (one YAML config per run in configs/; also a second stage)
metrics.py                    graded metrics + diagnostics + paired bootstrap
data/download.py              fetch starter data (pinned commit), DaLAJ (checksum), ScaLA (pinned commit)
data/dalaj.py                 load DaLAJ-GED and pair each error with its corrected sentence
data/build_dataset.py         -> data/out/{train,dev,test}.jsonl, no overlap across splits
data/corrupt.py               rule-based synthetic errors (one rule per error type)
data/build_synthetic.py       -> data/out/synth_*.jsonl
data/build_scala.py           ScaLA -> data/out/scala_*.jsonl (E7)
data/build_roundtrip.py       round-trip translations -> data/out/roundtrip_*.jsonl (E5)
data/error_types.py           map toy-data error descriptions to error types
data/text_utils.py            one spacing convention for all texts
experiments/run.sh            train configs and score them on every evaluation set
experiments/summary.py        results table over all runs and seeds
experiments/report.py         all metrics for one predictions file
experiments/compare.py        is model B really better than A? (paired bootstrap, multi-seed)
experiments/toy_cv.py         the toy stage: group folds, cross-validation, final configs (E8, E9 + toy)
experiments/speed.py          time predict.py like the starter's evaluate.py
experiments/analyze_toy_data.py   error-type distribution and score scale of the toy data
experiments/native_check.py   sample rule outputs for a human check, and score the answers
experiments/run_e0_baseline.sh    the starter baseline
tests/                        unit tests: error rules, metrics, bert_scorer vs transformers
results/                      toy statistics, rule check, first-round log
```
