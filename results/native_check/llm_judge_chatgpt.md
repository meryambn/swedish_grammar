# LLM judge (ChatGPT) on results/native_check/sentences.txt

This is NOT a native-speaker judgement. ChatGPT was asked which of the 45 sentences are ungrammatical.

- Judged grammatical: 3, 4, 26, 38. All others judged ungrammatical.
- Reproduce the table: `python -m experiments.native_check score --incorrect <all numbers except 3,4,26,38>`

| rule | judged incorrect / judged |
|---|---|
| adverb_negation, agreement, definiteness, gender, missing_or_extra_word, preposition, pronoun, verb_form, word_order | 4/4 each |
| compound | 3/4 (#38 *små flickor* is a valid phrase: a genuine rule error) |
| **all rules** | **39/40 = 98%** |
| controls (correct DaLAJ sentences) | 2/5 flagged: #29 (*finns … tvingade*, tense mix) and #39 (*handlar om endast*, adverb placement) |

The two flagged controls are DaLAJ "corrected" sentences that still contain a second error:
DaLAJ corrects one error per learner sentence, so some "good" texts are not fully grammatical.
