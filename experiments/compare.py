r"""Compare two models on the same data: is B really better than A, or could it be luck?

    python -m experiments.compare --a runs/e0/scores_dev.jsonl --b runs/nordic/e3_s14/scores_dev.jsonl --split data/out/dev.jsonl

Uses a paired cluster bootstrap (metrics.paired_bootstrap): both models are scored on the
same 1000 resamples of whole groups, and we report the 95% interval of the difference B - A.

With several seeds per model, pass one file per seed; the difference is averaged over seeds
(the interval is still conditional on these trained models; report the seed spread separately):
    python -m experiments.compare --split toy_train \
        --a runs/nordic/e1_s1{3,4,5}/scores_toy_train.jsonl \
        --b runs/nordic/e3_s1{3,4,5}/scores_toy_train.jsonl
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.report import load_gold, read_jsonl
from metrics import paired_bootstrap, roc_auc, spearman


def load_pred(path: Path, rows: list[dict]) -> np.ndarray:
    scores = {r["id"]: r["score"] for r in read_jsonl(path)}
    assert scores.keys() == {r["id"] for r in rows}, f"{path} must cover exactly the ids of the split"
    return np.array([scores[r["id"]] for r in rows], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, type=Path, nargs="+",
                    help="predictions of the reference model (one file per seed)")
    ap.add_argument("--b", required=True, type=Path, nargs="+", help="predictions of the new model (one file per seed)")
    ap.add_argument("--split", required=True, help="toy_train, toy_test or a labeled JSONL path")
    args = ap.parse_args()

    rows = load_gold(args.split)
    pred_a = [load_pred(path, rows) for path in args.a]
    pred_b = [load_pred(path, rows) for path in args.b]

    print(f"B = {', '.join(map(str, args.b))}\nA = {', '.join(map(str, args.a))}\n")
    print(f"{len(pred_a)} run(s) per model; A and B columns are means over runs\n")
    print("| metric | A | B | B − A | 95% CI of B − A | p | verdict |")
    print("|---|---|---|---|---|---|---|")
    for name, fn in [("Spearman", spearman), ("ROC-AUC", roc_auc)]:
        r = paired_bootstrap(rows, pred_a, pred_b, fn)
        verdict = ("B better" if r["diff"] > 0 else "B worse") if r["significant"] else "could be luck"
        mean_a = np.mean([fn(rows, p) for p in pred_a])
        mean_b = np.mean([fn(rows, p) for p in pred_b])
        print(f"| {name} | {mean_a:.3f} | {mean_b:.3f} | {r['diff']:+.3f} | "
              f"{r['ci'][0]:+.3f} to {r['ci'][1]:+.3f} | {r['p']:.3f} | {verdict} |")


if __name__ == "__main__":
    main()
