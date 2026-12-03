"""Load DaLAJ-GED (SuperLim 2.0) as good/poor records.

Each DaLAJ `incorrect` sentence is a real learner sentence with exactly one error left in;
everything else was corrected by hand. The error's character span and its correction are
given, so we can rebuild the fully corrected sentence and use it as the good twin.

We only pair a poor sentence with its rebuilt twin when the rebuilt text appears among
DaLAJ's own `correct` SweLL sentences (about 79% of cases). This rejects rebuilds that went
wrong, e.g. word-order errors where the "correction" is the same span. Poor sentences
without a confirmed twin are kept as poor texts in a group of their own.

`correct` sentences from course books (COCTAILL) have no twin and form their own groups.
"""

import hashlib
import json
from pathlib import Path

from .text_utils import normalize

DALAJ_DIR = Path(__file__).parent / "raw" / "dalaj" / "dalaj-ged-superlim"
SPLITS = {"train": "train", "dev": "dev", "test": "test"}

# DaLAJ's five coarse error categories (SweLL-gold taxonomy)
CATEGORIES = {"M": "morphology", "S": "syntax", "L": "lexical", "O": "spelling", "P": "punctuation"}


def _rebuild(sentence: str, start: int, stop: int, correction: str) -> str:
    """Replace the error span with its correction, keeping words separated by spaces."""
    left, right = sentence[:start], sentence[stop:]
    if correction:
        if left and not left[-1].isspace():
            left += " "
        if right and not right[0].isspace():
            right = " " + right
    return normalize(left + correction + right)


def _categories(error_label: str) -> list[str]:
    """'L, S' -> ['dalaj_lexical', 'dalaj_syntax']; unknown labels are dropped."""
    codes = [c.strip() for c in error_label.split(",")]
    return [f"dalaj_{CATEGORIES[c]}" for c in codes if c in CATEGORIES]


def load(split: str) -> tuple[list[dict], dict]:
    """Records for one DaLAJ split, plus counts for the data report.

    Each record: text, label (good/poor), n_errors, error, error_types, source, group.
    The score is added later by the dataset builder.
    """
    path = DALAJ_DIR / f"dalaj-ged-superlim_{SPLITS[split]}.jsonl"
    raw = [json.loads(line) for line in path.open(encoding="utf-8")]

    confirmed = {normalize(r["sentence"]) for r in raw
                 if r["label"] == "correct" and "SweLL" in r["meta"]["data_source"]}

    records, stats = [], {"paired": 0, "unpaired_poor": 0, "skipped": 0}
    twins_used = set()
    for i, r in enumerate(raw):
        text = normalize(r["sentence"])
        meta = r["meta"]
        if r["label"] == "correct":
            if text not in confirmed:  # course-book sentence, no twin
                records.append(_record(text, "good", [], "", "dalaj-coctaill", f"dalaj-{split}-c{i}"))
            continue  # SweLL correct sentences are added below, as twins

        types = _categories(meta["error_label"])
        if not types:  # unlabeled error, e.g. 'TA BORT'
            stats["skipped"] += 1
            continue
        span, correction = meta["confusion_pair"]["incorrect_span"], meta["confusion_pair"]["correction"] or ""
        error = f"{', '.join(t.removeprefix('dalaj_') for t in types)}: '{span}' -> '{correction}'"
        fixed = _rebuild(r["sentence"], meta["error_span"]["start"], meta["error_span"]["stop"], correction)

        if fixed != text and fixed in confirmed:
            # no split in the name, so sentence families can be compared across splits
            group = f"dalaj-{hashlib.md5(fixed.encode()).hexdigest()[:10]}"
            if fixed not in twins_used:  # one good record per corrected sentence
                twins_used.add(fixed)
                records.append(_record(fixed, "good", [], "", "dalaj-swell", group))
            records.append(_record(text, "poor", types, error, "dalaj-swell", group))
            stats["paired"] += 1
        else:
            records.append(_record(text, "poor", types, error, "dalaj-swell", f"dalaj-{split}-p{i}"))
            stats["unpaired_poor"] += 1
    return records, stats


def _record(text: str, label: str, types: list[str], error: str, source: str, group: str) -> dict:
    # one marked span = one error, even when DaLAJ gives it two categories ("L, S")
    return {"text": text, "label": label, "n_errors": 1 if label == "poor" else 0,
            "error": error, "error_types": types, "source": source, "group": group}
