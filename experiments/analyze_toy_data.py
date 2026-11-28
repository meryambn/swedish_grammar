"""Describe the toy training data: which error types it contains and how scores depend on error count.

    python -m experiments.analyze_toy_data

Writes results/toy_error_distribution.json, which the data builder uses later to sample
synthetic errors in the same proportions as the toy data (experiment E4).
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from data.error_types import error_types

TOY_TRAIN = Path("data/raw/starter/data/train.jsonl")
OUT = Path("results/toy_error_distribution.json")


def main() -> None:
    rows = [json.loads(line) for line in TOY_TRAIN.open(encoding="utf-8")]
    poor = [r for r in rows if r["label"] == "poor"]
    print(f"{len(rows)} texts: {len(rows) - len(poor)} good, {len(poor)} poor\n")

    # 1. Error types (one count per error, so a text with 3 errors counts 3 times)
    type_counts = Counter(t for r in poor for t in error_types(r["error"]))
    total = sum(type_counts.values())
    print(f"{'error type':24s} {'count':>5s} {'share':>6s}")
    for t, c in type_counts.most_common():
        print(f"{t:24s} {c:5d} {c / total:6.1%}")

    # 2. Gold score by number of errors -> the label scale for our own training data
    by_n = defaultdict(list)
    for r in rows:
        by_n[len(error_types(r["error"]))].append(r["score"])
    print(f"\n{'errors':>6s} {'texts':>5s} {'mean score':>10s} {'min':>5s} {'max':>5s}")
    scale = {}
    for n in sorted(by_n):
        s = np.array(by_n[n])
        scale[n] = round(float(s.mean()), 3)
        print(f"{n:6d} {len(s):5d} {s.mean():10.3f} {s.min():5.2f} {s.max():5.2f}")

    # 3. Score by error type, for texts with exactly one error
    single = defaultdict(list)
    for r in poor:
        types = error_types(r["error"])
        if len(types) == 1:
            single[types[0]].append(r["score"])
    print(f"\nsingle-error texts: mean score by type")
    for t, s in sorted(single.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {t:24s} n={len(s):3d} mean={np.mean(s):.3f}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "type_share": {t: round(c / total, 4) for t, c in type_counts.most_common()},
        "score_by_n_errors": scale,
        "n_errors_share": {n: round(len(by_n[n]) / len(poor), 4) for n in sorted(by_n) if n > 0},
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
