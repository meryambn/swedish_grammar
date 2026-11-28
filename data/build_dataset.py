"""Build our train/dev/test data from all sources.

    python -m data.build_dataset

Writes data/out/{train,dev,test}.jsonl. Every record has:
    id, text, score, label (good/poor), n_errors, error, error_types, source, group

- Splits follow the sources' official splits (DaLAJ train/dev/test).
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


def main() -> None:
    scale = load_score_scale()
    OUT_DIR.mkdir(exist_ok=True)
    for split in SPLITS:
        records, stats = dalaj.load(split)
        records = deduplicate(records)
        for i, r in enumerate(records):
            r["id"] = f"{split}-{i}"
            r["score"] = scale[min(r["n_errors"], max(scale))]

        with (OUT_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        labels = Counter(r["label"] for r in records)
        print(f"{split:5s} {len(records):6d} texts  good={labels['good']}  poor={labels['poor']}  "
              f"dalaj pairs={stats['paired']}  unpaired poor={stats['unpaired_poor']}  skipped={stats['skipped']}")


if __name__ == "__main__":
    main()
