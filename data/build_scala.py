"""Convert ScaLA (Scandinavian linguistic acceptability) into our format, for experiment E7.

    python -m data.build_scala          # -> data/out/scala_{sv,da,nb,nn}.jsonl

ScaLA makes its incorrect sentences from Universal Dependencies treebanks by deleting a word
or swapping two neighbouring words. Correct -> score for 0 errors, incorrect -> score for 1 error.

ScaLA does not store which correct sentence a corrupted one came from, but most twins are in the
data (~80% for Swedish). We recover them by matching words, so a sentence and its corrupted copy
share a `group`, as everywhere else in our data. Corrupted texts without a twin get their own group.
Each language is capped at MAX_PER_LANGUAGE texts (the size of Swedish ScaLA), sampling whole groups.
"""

import json
from random import Random

import pyarrow.parquet as pq

from .build_dataset import OUT_DIR, deduplicate, load_score_scale
from .download import RAW_DIR, SCALA_LANGUAGES
from .text_utils import normalize

MAX_PER_LANGUAGE = 7434


def find_twins(rows: list[dict]) -> dict[int, int]:
    """Map the index of each corrupted row to the index of the correct row it was made from."""
    swapped, deleted = {}, {}   # word pattern of a possible corruption -> index of the correct row
    for i, r in enumerate(rows):
        if r["label"] == "correct":
            words = r["text"].split()
            swapped.setdefault(tuple(sorted(words)), i)                 # a swap keeps the same words
            for k in range(len(words)):
                deleted.setdefault(tuple(words[:k] + words[k + 1:]), i)  # a deletion drops one of them
    twins = {}
    for i, r in enumerate(rows):
        if r["label"] == "incorrect":
            words = r["text"].split()
            key, index = ((tuple(sorted(words)), swapped) if r["corruption_type"] == "flip_neighbours"
                          else (tuple(words), deleted))
            if key in index:
                twins[i] = index[key]
    return twins


def main() -> None:
    scale = load_score_scale()
    for lang in SCALA_LANGUAGES:
        rows = pq.read_table(RAW_DIR / "scala" / lang / "full_train-00000-of-00001.parquet").to_pylist()
        twins = find_twins(rows)
        records = []
        for i, r in enumerate(rows):
            poor = r["label"] == "incorrect"
            records.append({"text": normalize(r["text"]), "label": "poor" if poor else "good",
                            "n_errors": int(poor), "error": r["corruption_type"],
                            "error_types": [f"scala_{r['corruption_type']}"] if poor else [],
                            "source": f"scala_{lang}", "group": f"scala-{lang}-{twins.get(i, i)}",
                            "score": scale[int(poor)]})
        records = deduplicate(records)

        groups: dict[str, list[dict]] = {}
        for r in records:
            groups.setdefault(r["group"], []).append(r)
        if len(records) > MAX_PER_LANGUAGE:
            keys = sorted(groups)
            Random(13).shuffle(keys)
            records, n = [], 0
            for k in keys:
                if n + len(groups[k]) <= MAX_PER_LANGUAGE:
                    records += groups[k]
                    n += len(groups[k])
        for i, r in enumerate(records):
            r["id"] = f"scala_{lang}-{i}"

        path = OUT_DIR / f"scala_{lang}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        poor = [r for r in records if r["label"] == "poor"]
        paired = sum(len(groups[r["group"]]) > 1 for r in poor)
        print(f"wrote {path}: {len(records)} texts, {len(poor)} poor, "
              f"{paired / len(poor):.0%} of them paired with their source")


if __name__ == "__main__":
    main()
