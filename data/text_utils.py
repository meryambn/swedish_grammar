"""Text helpers shared by all data sources."""

import re


def normalize(text: str) -> str:
    """One spacing convention for every text we store.

    All good and poor texts go through this, so the model cannot tell them apart
    by spacing artefacts of an edit (e.g. a stray space before a comma).
    """
    text = " ".join(text.split())                     # collapse whitespace
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)      # no space before punctuation
    text = re.sub(r"([,;])(?=\w)", r"\1 ", text)      # one space after comma/semicolon
    return text
