"""Build our train/dev/test data from all sources.

    python -m data.build_dataset

Writes data/out/{train,dev,test}.jsonl and {dev,test}_learner.jsonl (learner sentences only). Every record has:
    id, text, score, label (good/poor), n_errors, error, error_types, source, group

- Splits follow DaLAJ's official train/dev/test, minus texts and sentence families shared across
  splits (removed from train, then dev; test is unchanged).
- A good text and its corrupted copies share a `group` and always stay in one split.
- Scores follow the toy data: the mean toy score for 0, 1, 2, 3 errors
  (results/toy_error_distribution.json, made by experiments/analyze_toy_data.py).

Sources so far: DaLAJ-GED. Synthetic errors are added in a later step.
"""

import json
from collections import Counter
from pathlib import Path

from . import dalaj

OUT_DIR = Path(__file__).parent / "out"
SCALE_FILE = Path(__file__).parent.parent / "results" / "toy_error_distribution.json"
SPLITS = ["train", "dev", "test"]


def load_score_scale() -> dict[int, float]:
    scale = json.loads(SCALE_FILE.read_text(encoding="utf-8"))["score_by_n_errors"]
    return {int(n): s for n, s in scale.items()}


def deduplicate(records: list[dict]) -> list[dict]:
    """Keep the first copy of each text; drop texts that occur with both labels."""
    labels: dict[str, set] = {}
    for r in records:
        labels.setdefault(r["text"], set()).add(r["label"])
    seen, out = set(), []
    for r in records:
        if len(labels[r["text"]]) == 1 and r["text"] not in seen:
            seen.add(r["text"])
            out.append(r)
    return out


def remove_overlap(records: list[dict], held_out: list[dict]) -> tuple[list[dict], int]:
    """Drop records whose text, or whose whole sentence family (group), also occurs in `held_out`."""
    texts = {r["text"] for r in held_out}
    groups = {r["group"] for r in held_out}
    kept = [r for r in records if r["text"] not in texts and r["group"] not in groups]
    return kept, len(records) - len(kept)


def main() -> None:
    scale = load_score_scale()
    OUT_DIR.mkdir(exist_ok=True)
    data, stats = {}, {}
    for split in SPLITS:
        records, stats[split] = dalaj.load(split)
        data[split] = deduplicate(records)

    # DaLAJ's official splits share a few texts and sentence families. Test stays as it is;
    # dev loses what is in test, train loses what is in dev or test.
    data["dev"], dropped_dev = remove_overlap(data["dev"], data["test"])
    data["train"], dropped_train = remove_overlap(data["train"], data["dev"] + data["test"])
    print(f"removed overlap: {dropped_dev} dev texts (shared with test), "
          f"{dropped_train} train texts (shared with dev/test)")

    for split in SPLITS:
        records = data[split]
        for i, r in enumerate(records):
            r["id"] = f"{split}-{i}"
            r["score"] = scale[min(r["n_errors"], max(scale))]
        write(OUT_DIR / f"{split}.jsonl", records)
        if split != "train":
            # learner sentences only: without the course-book sentences, which are all good, so a model
            # cannot score well just by recognising course-book style
            write(OUT_DIR / f"{split}_learner.jsonl", [r for r in records if r["source"] != "dalaj-coctaill"])

        labels = Counter(r["label"] for r in records)
        st = stats[split]
        print(f"{split:5s} {len(records):6d} texts  good={labels['good']}  poor={labels['poor']}  "
              f"dalaj pairs={st['paired']}  unpaired poor={st['unpaired_poor']}  skipped={st['skipped']}")


def write(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
