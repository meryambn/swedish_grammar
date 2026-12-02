# Native speaker 1 (Reddit r/svenska) on results/native_check/sentences.txt

Answer as given (one anonymous native speaker, independent of the LLM judge):

- Incorrect: 1, 2, 6–25, 27, 28, 30, 32–37, 39–45
- Correct: 3, 4, 5, 26, 29
- Unsure: 31 ("technically correct, but it doesn't make sense"), 38 ("not sure if you mean *små flickor* or *småflickor*")

Reproduce: `python -m experiments.native_check score --incorrect 1,2,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,30,32,33,34,35,36,37,39,40,41,42,43,44,45 --unsure 31,38`

| rule | judged incorrect / judged |
|---|---|
| adverb_negation, agreement, definiteness, gender, missing_or_extra_word, verb_form, word_order | 4/4 each |
| compound, preposition | 3/3 each (one unsure each: #38 *små flickor*, #31 *kär hos*) |
| pronoun | 3/4: #5 *stör dem inte* (rule *de → dem*) judged correct |
| **all rules** | **37/38 = 97%** |
| controls (correct DaLAJ sentences) | 1/5 flagged: #39 *handlar om endast* |

## Compared with the LLM judge (llm_judge_chatgpt.md)

On the 43 sentences both judged, they agree on 41 (95%). Disagreements:

- #5 *stör dem inte*: the speaker accepts subject *dem*, common in everyday Swedish although the written
  norm is *de*; ChatGPT follows the norm. The *de → dem* rule produces an error that natives do not always see.
- #29 (correct control, *finns … tvingade*): ChatGPT flagged it, the speaker did not; the LLM is stricter.
- Both flagged control #39, a DaLAJ correct sentence (DaLAJ means its correct versions to have every error
  corrected, so this would be an annotation slip); a second native speaker finds it fine (see below), so it
  is borderline rather than a known error.

## Informal comment from a second native speaker (two sentences only)

- #31 *Kan man bli kär hos någon man inte har sett?*: grammatical, just strange ("fall in love at someone's
  place"). So the preposition swap *i → hos* produced a grammatical sentence: a miss for that rule.
- #39 (correct control, *handlar om endast*): "perfectly fine, it just makes very little sense". Speaker 1
  flagged it, so native speakers disagree on this one: grammaticality judgements have borderline cases.
- The commenter also noted that the LLM judge confuses sentences that are odd in meaning with
  ungrammatical ones; only grammar is scored in this task.

## Third respondent (full answer, not used for precision)

"Number 4 is technically correct in the right context, albeit with a clunky vibe. All others are straight up
erroneous in some way (in 39 I guess you COULD mean 'they' instead of the supposed 'it' spelling error)."

That marks 40/40 rule outputs ungrammatical but also 4/5 correct control sentences (#3, #26, #29, #39), so
the answers do not separate correct from incorrect sentences (possibly judging style, or assuming every
sentence has an error). This is what the controls are for; the answer is not used for rule precision.
The reading of #39 (*De* as a typo for *Det*) fits its borderline status.
