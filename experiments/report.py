"""Score a predictions file with all our metrics and print a Markdown report.

    python -m experiments.report --scores scores.jsonl --split toy_test [--name E0-baseline]

--split   which gold data the predictions are for: toy_train, toy_test, or a path to
          any labeled JSONL (id, text, score, label, optionally group and error)
--name    if given, also appends the report to results/log.md

Pair accuracy needs `group` ids, which the toy test set does not have, so it is only
shown for splits that have them (toy train and our own dev set).
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from metrics import bootstrap_ci, false_alarms, pair_accuracy, roc_auc, spearman, spearman_poor

STARTER = Path("data/raw/starter/data")
RESULTS = Path("results/log.md")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold(split: str) -> list[dict]:
    if split == "toy_train":
        return read_jsonl(STARTER / "train.jsonl")
    if split == "toy_test":
        labels = {r["id"]: r for r in read_jsonl(STARTER / "test_labels.jsonl")}
        return [{**r, **labels[r["id"]]} for r in read_jsonl(STARTER / "test.jsonl")]
    return read_jsonl(Path(split))


def report(rows: list[dict], pred: np.ndarray) -> str:
    lines = ["| metric | value | 95% CI |", "|---|---|---|"]
    for name, fn in [("Spearman", spearman), ("ROC-AUC", roc_auc), ("Spearman (poor only)", spearman_poor)]:
        if np.isnan(fn(rows, pred)):
            lines.append(f"| {name} | n/a (all poor texts have the same gold score) | |")
            continue
        lo, hi = bootstrap_ci(rows, pred, fn)
        lines.append(f"| {name} | {fn(rows, pred):.3f} | {lo:.3f}–{hi:.3f} |")

    if all("group" in r for r in rows):
        lines += ["", "Pair accuracy (good text scores above its own corrupted copy):", "",
                  "| error type | accuracy | pairs |", "|---|---|---|"]
        lines += [f"| {t} | {acc:.3f} | {n} |" for t, (acc, n) in pair_accuracy(rows, pred).items()]

    lines += ["", "Good texts by length (false alarms = good texts scored below 0.5):", "",
              "| words | n | mean score | below 0.5 |", "|---|---|---|---|"]
    lines += [f"| {b['words']} | {b['n']} | {b['mean_score']:.3f} | {b['below_0.5']:.1%} |"
              for b in false_alarms(rows, pred)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--name", help="experiment name; appends the report to results/log.md")
    args = ap.parse_args()

    rows = load_gold(args.split)
    scores = {r["id"]: r["score"] for r in read_jsonl(args.scores)}
    assert scores.keys() == {r["id"] for r in rows}, "predictions must cover exactly the ids of the split"
    pred = np.array([scores[r["id"]] for r in rows], dtype=float)

    text = report(rows, pred)
    print(text)
    if args.name:
        RESULTS.parent.mkdir(exist_ok=True)
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(f"\n## {args.name} on {args.split} ({date.today()})\n\n{text}\n")
        print(f"\nappended to {RESULTS}")


if __name__ == "__main__":
    main()
