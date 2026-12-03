"""Map the free-text `error` descriptions of the toy data to a small set of error types.

The toy data describes the errors of a poor text in one string, with several errors
separated by ";", e.g.
    "wrong verb form ('anställt' -> 'anställde'); wrong plural form ('medarbetare' -> ...)"

We split on ";" and give each part the first type whose keywords it contains.
This is an approximation (a few descriptions use ";" inside one error), which is
good enough to count error types and to break metrics down by type.
"""

# Checked in order: the first type with a matching keyword wins.
# Order matters, e.g. "plural agreement" must hit `agreement` before `plural`,
# and "pronoun gender" must hit `pronoun` before `gender`.
ERROR_TYPES: list[tuple[str, list[str]]] = [
    ("garbled", ["word salad", "multiple", "unclear"]),
    ("word_order", ["v2", "verb-second", "word order"]),
    ("adverb_negation", ["negation", "adverb order", "adverb placement", "adverb/negation"]),
    ("pronoun", ["pronoun", "de/dem", "reflexive", "subject form", "object form", "possessive", "varandra"]),
    ("agreement", ["agreement"]),
    ("gender", ["gender", "en-word", "ett-word"]),
    ("definiteness", ["definite"]),
    ("preposition", ["preposition"]),
    ("compound", ["compound"]),
    ("plural", ["plural"]),
    ("verb_form", ["verb form", "tense", "infinitive", "imperative", "auxiliary", "passive", "brukade"]),
    ("missing_or_extra_word", ["missing", "superfluous", "without conjunction"]),
    ("lexical", ["calque", "anglicism", "means", "comparative", "superlative", "adverb form",
                 "adverbial form", "wrong form"]),
]


def error_parts(error: str) -> list[str]:
    """Split an error description into one part per error.

    A part starting with "needs" explains the previous error rather than adding one
    ("'därför' means therefore; needs 'eftersom' ..."), so it is merged back.
    """
    parts: list[str] = []
    for p in (p.strip() for p in error.split(";")):
        if not p:
            continue
        if p.startswith("needs") and parts:
            parts[-1] += "; " + p
        else:
            parts.append(p)
    return parts


def classify(part: str) -> str:
    """Error type of one error description, or 'other'."""
    text = part.lower()
    for name, keywords in ERROR_TYPES:
        if any(k in text for k in keywords):
            return name
    return "other"


def error_types(error: str | None) -> list[str]:
    """One type per error in the description (empty for good texts)."""
    return [classify(p) for p in error_parts(error or "")]
