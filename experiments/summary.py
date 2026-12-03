"""Results table for all runs: Spearman (ROC-AUC) per evaluation set, mean ± standard deviation over seeds.

    python -m experiments.summary                         # runs/nordic
    python -m experiments.summary --runs runs/archive_nordic_v1

A run folder named <experiment>_s<seed> (e.g. e3_s15) counts as one seed of <experiment>.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.compare import load_pred
from experiments.report import load_gold
from metrics import roc_auc, spearman

SETS = {  # column name: (scores file suffix, gold labels)
    "toy test": ("toy_test", "toy_test"),
    "toy train": ("toy_train", "toy_train"),
    "DaLAJ dev": ("dev", "data/out/dev.jsonl"),
    "DaLAJ test": ("test", "data/out/test.jsonl"),
    "DaLAJ test, learner only": ("test_learner", "data/out/test_learner.jsonl"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs/nordic"))
    args = ap.parse_args()

    experiments = defaultdict(list)
    for d in sorted(args.runs.iterdir()):
        exp, _, seed = d.name.rpartition("_s")
        if d.is_dir() and exp and seed.isdigit():   # e3_s14 yes; e3_soup (weight average) no
            experiments[exp].append(d)
    gold = {name: load_gold(path) for name, (_, path) in SETS.items()}

    print("| experiment | seeds | " + " | ".join(SETS) + " |")
    print("|---|---|" + "---|" * len(SETS))
    for exp, dirs in experiments.items():
        cells = []
        for name, (suffix, _) in SETS.items():
            files = [d / f"scores_{suffix}.jsonl" for d in dirs]
            # models trained on the toy train texts: their toy train score is not a test (see toy_cv.py)
            seen_toy = name == "toy train" and any("toy_cv" in (d / "config.yaml").read_text(encoding="utf-8")
                                                   for d in dirs if (d / "config.yaml").exists())
            if seen_toy or not all(f.exists() for f in files):
                cells.append("—")
                continue
            preds = [load_pred(f, gold[name]) for f in files]
            s = [spearman(gold[name], p) for p in preds]
            a = np.mean([roc_auc(gold[name], p) for p in preds])
            spread = f" ± {np.std(s, ddof=1):.3f}" if len(s) > 1 else ""
            cells.append(f"{np.mean(s):.3f}{spread} ({a:.3f})")
        print(f"| {exp} | {len(dirs)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
