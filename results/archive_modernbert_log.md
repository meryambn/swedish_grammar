> First-round log (ModernBERT-base), written before the experiments were renumbered.
> Old → new: E2 → E1 (DaLAJ), E3 → E2 (+ synthetic errors). E0 and E4–E7 keep their numbers.


## E0 starter baseline on toy_test (2026-11-27)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.528 | 0.375–0.661 |
| ROC-AUC | 0.783 | 0.698–0.862 |
| Spearman (poor only) | 0.484 | 0.276–0.650 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 34 | 0.761 | 0.0% |
| 10-19 | 20 | 0.722 | 10.0% |
| 20+ | 6 | 0.779 | 0.0% |

## E0 starter baseline on data/out/dev.jsonl (2026-11-27)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.523 | 0.494–0.549 |
| ROC-AUC | 0.802 | 0.786–0.817 |
| Spearman (poor only) | n/a (all poor texts have the same gold score) | |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| dalaj_lexical | 0.782 | 380 |
| dalaj_punctuation | 0.810 | 168 |
| dalaj_syntax | 0.826 | 351 |
| all | 0.842 | 1801 |
| dalaj_morphology | 0.879 | 629 |
| dalaj_spelling | 0.896 | 374 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 1034 | 0.691 | 3.0% |
| 10-19 | 971 | 0.673 | 13.5% |
| 20+ | 378 | 0.645 | 17.2% |

## E2 fine-tuned ModernBERT-base, DaLAJ only on data/out/dev.jsonl (2026-11-27)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.703 | 0.688–0.718 |
| ROC-AUC | 0.906 | 0.897–0.915 |
| Spearman (poor only) | n/a (all poor texts have the same gold score) | |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| dalaj_lexical | 0.763 | 380 |
| dalaj_syntax | 0.848 | 351 |
| all | 0.872 | 1801 |
| dalaj_spelling | 0.913 | 374 |
| dalaj_morphology | 0.917 | 629 |
| dalaj_punctuation | 0.946 | 168 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 1034 | 0.832 | 2.5% |
| 10-19 | 971 | 0.768 | 8.3% |
| 20+ | 378 | 0.657 | 28.6% |

## E2 fine-tuned ModernBERT-base, DaLAJ only on toy_test (2026-11-27)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.705 | 0.582–0.786 |
| ROC-AUC | 0.872 | 0.799–0.932 |
| Spearman (poor only) | 0.598 | 0.404–0.747 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 34 | 0.831 | 0.0% |
| 10-19 | 20 | 0.834 | 0.0% |
| 20+ | 6 | 0.751 | 0.0% |

## E3 dev on data/out/dev.jsonl (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.714 | 0.700–0.728 |
| ROC-AUC | 0.912 | 0.904–0.920 |
| Spearman (poor only) | n/a (all poor texts have the same gold score) | |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| dalaj_lexical | 0.780 | 380 |
| dalaj_syntax | 0.843 | 351 |
| all | 0.880 | 1801 |
| dalaj_morphology | 0.917 | 629 |
| dalaj_spelling | 0.936 | 374 |
| dalaj_punctuation | 0.958 | 168 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 1034 | 0.895 | 1.7% |
| 10-19 | 971 | 0.825 | 2.9% |
| 20+ | 378 | 0.693 | 13.2% |

## E3 toy test on toy_test (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.818 | 0.746–0.864 |
| ROC-AUC | 0.942 | 0.897–0.974 |
| Spearman (poor only) | 0.605 | 0.395–0.768 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 34 | 0.939 | 0.0% |
| 10-19 | 20 | 0.909 | 0.0% |
| 20+ | 6 | 0.801 | 0.0% |

## E2 synth dev on data/out/synth_uniform_dev.jsonl (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.483 | 0.458–0.507 |
| ROC-AUC | 0.775 | 0.763–0.788 |
| Spearman (poor only) | 0.225 | 0.183–0.266 |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| pronoun | 0.891 | 437 |
| preposition | 0.927 | 252 |
| all | 0.942 | 2000 |
| compound | 0.950 | 241 |
| agreement | 0.951 | 205 |
| missing_or_extra_word | 0.956 | 366 |
| gender | 0.961 | 370 |
| word_order | 0.962 | 159 |
| definiteness | 0.970 | 133 |
| adverb_negation | 0.981 | 105 |
| verb_form | 1.000 | 322 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 362 | 0.827 | 3.0% |
| 10-19 | 518 | 0.756 | 8.5% |
| 20+ | 259 | 0.649 | 30.5% |

## E3 synth dev on data/out/synth_uniform_dev.jsonl (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.846 | 0.836–0.857 |
| ROC-AUC | 0.976 | 0.971–0.981 |
| Spearman (poor only) | 0.575 | 0.543–0.607 |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| gender | 0.986 | 370 |
| word_order | 0.987 | 159 |
| compound | 0.988 | 241 |
| all | 0.992 | 2000 |
| preposition | 0.992 | 252 |
| missing_or_extra_word | 0.995 | 366 |
| pronoun | 0.995 | 437 |
| verb_form | 1.000 | 322 |
| agreement | 1.000 | 205 |
| definiteness | 1.000 | 133 |
| adverb_negation | 1.000 | 105 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 362 | 0.891 | 1.7% |
| 10-19 | 518 | 0.821 | 3.5% |
| 20+ | 259 | 0.687 | 14.7% |

## E4 toy test on toy_test (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.777 | 0.677–0.842 |
| ROC-AUC | 0.919 | 0.862–0.965 |
| Spearman (poor only) | 0.630 | 0.410–0.779 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 34 | 0.915 | 0.0% |
| 10-19 | 20 | 0.893 | 0.0% |
| 20+ | 6 | 0.831 | 0.0% |

## E4 dev on data/out/dev.jsonl (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.716 | 0.702–0.730 |
| ROC-AUC | 0.913 | 0.905–0.922 |
| Spearman (poor only) | n/a (all poor texts have the same gold score) | |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| dalaj_lexical | 0.758 | 380 |
| dalaj_syntax | 0.859 | 351 |
| all | 0.880 | 1801 |
| dalaj_morphology | 0.927 | 629 |
| dalaj_spelling | 0.932 | 374 |
| dalaj_punctuation | 0.940 | 168 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 1034 | 0.876 | 1.6% |
| 10-19 | 971 | 0.820 | 3.0% |
| 20+ | 378 | 0.687 | 15.3% |

## E4 synth dev on data/out/synth_uniform_dev.jsonl (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.842 | 0.831–0.853 |
| ROC-AUC | 0.970 | 0.964–0.975 |
| Spearman (poor only) | 0.593 | 0.563–0.622 |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| gender | 0.986 | 370 |
| word_order | 0.987 | 159 |
| compound | 0.988 | 241 |
| preposition | 0.988 | 252 |
| all | 0.992 | 2000 |
| definiteness | 0.992 | 133 |
| missing_or_extra_word | 0.995 | 366 |
| agreement | 0.995 | 205 |
| pronoun | 0.998 | 437 |
| verb_form | 1.000 | 322 |
| adverb_negation | 1.000 | 105 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 362 | 0.872 | 1.7% |
| 10-19 | 518 | 0.811 | 3.7% |
| 20+ | 259 | 0.682 | 15.8% |

## E2 toy train on toy_train (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.670 | 0.615–0.717 |
| ROC-AUC | 0.862 | 0.832–0.893 |
| Spearman (poor only) | 0.470 | 0.369–0.574 |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| preposition | 0.846 | 13 |
| pronoun | 0.933 | 15 |
| verb_form | 0.974 | 38 |
| all | 0.975 | 159 |
| word_order | 1.000 | 22 |
| plural | 1.000 | 9 |
| agreement | 1.000 | 27 |
| compound | 1.000 | 9 |
| gender | 1.000 | 22 |
| adverb_negation | 1.000 | 12 |
| definiteness | 1.000 | 21 |
| missing_or_extra_word | 1.000 | 4 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 136 | 0.851 | 0.0% |
| 10-19 | 84 | 0.825 | 0.0% |
| 20+ | 19 | 0.811 | 0.0% |

## E3 toy train on toy_train (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.736 | 0.694–0.776 |
| ROC-AUC | 0.932 | 0.907–0.955 |
| Spearman (poor only) | 0.304 | 0.182–0.425 |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| preposition | 0.923 | 13 |
| agreement | 0.926 | 27 |
| verb_form | 0.934 | 38 |
| all | 0.965 | 159 |
| pronoun | 1.000 | 15 |
| word_order | 1.000 | 22 |
| plural | 1.000 | 9 |
| compound | 1.000 | 9 |
| gender | 1.000 | 22 |
| adverb_negation | 1.000 | 12 |
| definiteness | 1.000 | 21 |
| missing_or_extra_word | 1.000 | 4 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 136 | 0.937 | 0.0% |
| 10-19 | 84 | 0.903 | 1.2% |
| 20+ | 19 | 0.830 | 5.3% |

## E4 toy train on toy_train (2026-11-28)

| metric | value | 95% CI |
|---|---|---|
| Spearman | 0.744 | 0.700–0.782 |
| ROC-AUC | 0.932 | 0.907–0.954 |
| Spearman (poor only) | 0.406 | 0.275–0.510 |

Pair accuracy (good text scores above its own corrupted copy):

| error type | accuracy | pairs |
|---|---|---|
| preposition | 0.923 | 13 |
| verb_form | 0.961 | 38 |
| all | 0.984 | 159 |
| pronoun | 1.000 | 15 |
| word_order | 1.000 | 22 |
| plural | 1.000 | 9 |
| agreement | 1.000 | 27 |
| compound | 1.000 | 9 |
| gender | 1.000 | 22 |
| adverb_negation | 1.000 | 12 |
| definiteness | 1.000 | 21 |
| missing_or_extra_word | 1.000 | 4 |

Good texts by length (false alarms = good texts scored below 0.5):

| words | n | mean score | below 0.5 |
|---|---|---|---|
| 0-9 | 136 | 0.912 | 0.0% |
| 10-19 | 84 | 0.883 | 0.0% |
| 20+ | 19 | 0.835 | 0.0% |
