"""The toy stage: does training on the toy data itself (in-domain data) help? Judged by 5-fold cross-validation.

The 478 toy train texts are split into 5 folds by group (a text and its corrupted copy stay together).
For each fold, a model is trained with the other 4 folds and scores the held-out fold, so every toy train
text gets a score from a model that never saw it. The toy test is not used here.

Two ways to add the toy texts to the E3 recipe:
    mix     E3 training data + the toy texts repeated 10 times (~9% of the training texts)
    stage2  start from the finished E3 model of the same seed and train briefly on the toy texts only

    python -m experiments.toy_cv folds                         # data/out/toy_cv/
    python -m experiments.toy_cv run --variant stage2 --seed 13
    python -m experiments.toy_cv score --variant stage2 --seeds 13 14 15
    python -m experiments.toy_cv final --variant stage2 --seed 13   # writes configs/nordic_e8b_s13.yaml

--base e9kbbert does the same on top of another finished experiment (runs/nordic/e9kbbert_s13) instead of
E3; its final run is called e9kbbert_toy. `score --base e11 --against e9kbbert` compares two bases, both with the
toy stage and both cross-validated.

`final` trains on all 478 toy texts; score it with `bash experiments/run.sh nordic_e8b_s13` (its toy train
scores are then not held out and must be ignored).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from data.text_utils import normalize
from experiments.compare import load_pred
from metrics import paired_bootstrap, roc_auc, spearman

TOY_TRAIN = Path("data/raw/starter/data/train.jsonl")
OUT = Path("data/out/toy_cv")
K = 5
REPEAT = 10   # mix: toy texts are ~1% of the training data otherwise
STAGE2 = dict(epochs=5, batch_size=16, learning_rate=2.0e-5, warmup_ratio=0.1)   # fixed before running
VARIANT_NAME = {"mix": "e8a", "stage2": "e8b"}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def make_folds() -> None:
    rows = [{**r, "text": normalize(r["text"])} for r in read(TOY_TRAIN)]
    groups = sorted({r["group"] for r in rows})
    fold_of = {g: i % K for i, g in enumerate(np.random.default_rng(0).permutation(groups))}
    for k in range(K):
        write(OUT / f"fold{k}_train.jsonl", [r for r in rows if fold_of[r["group"]] != k])
        write(OUT / f"fold{k}_heldout.jsonl", [r for r in rows if fold_of[r["group"]] == k])
    write(OUT / "toy_train_all.jsonl", rows)
    print(f"{len(rows)} texts, {len(groups)} groups -> {K} folds in {OUT}")


def prefix(variant: str, base: str) -> str:
    return variant if base == "e3" else f"{variant}_{base}"


def config(variant: str, seed: int, train_file: str, output_dir: str, base_exp: str = "e3") -> dict:
    # the base run's own config (train.py saves a copy next to the model)
    base = yaml.safe_load(open(f"runs/nordic/{base_exp}_s{seed}/config.yaml", encoding="utf-8"))
    if variant == "mix":
        return {**base, "train_files": base["train_files"] + [train_file] * REPEAT, "output_dir": output_dir}
    return {**base, **STAGE2, "model_name": f"runs/nordic/{base_exp}_s{seed}/best", "model_revision": None,
            "train_files": [train_file], "output_dir": output_dir, "select_best": False}


def run(variant: str, seed: int, base: str) -> None:
    env = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONIOENCODING": "utf-8"}
    for k in range(K):
        name = f"{prefix(variant, base)}_s{seed}_f{k}"
        cfg_path = Path(f"configs/toy_cv/{name}.yaml")
        out = Path(f"runs/toy_cv/{name}")
        cfg = config(variant, seed, (OUT / f"fold{k}_train.jsonl").as_posix(), out.as_posix(), base)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(f"# cross-validation ({variant} on {base}), seed {seed}, fold {k}; made by experiments/toy_cv.py\n"
                            + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "train.log", "w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "train.py", "--config", str(cfg_path)], stdout=log, stderr=log,
                           env=env, check=True)
        subprocess.run([sys.executable, "predict.py", "--model", str(out / "best"),
                        "--input", str(OUT / f"fold{k}_heldout.jsonl"),
                        "--output", str(out / "scores_heldout.jsonl")], env=env, check=True)
        print(f"{name} done", flush=True)


def heldout(variant: str, seed: int, base_exp: str, gold: list[dict]) -> np.ndarray:
    """Cross-validated toy train scores: each text scored by the fold model that never saw it."""
    scores = {}
    for k in range(K):
        run_dir = Path(f"runs/toy_cv/{prefix(variant, base_exp)}_s{seed}_f{k}")
        scores |= {r["id"]: r["score"] for r in read(run_dir / "scores_heldout.jsonl")}
    return np.array([scores[r["id"]] for r in gold])


def score(variant: str, seeds: list[int], base_exp: str, against: str | None = None) -> None:
    """Compare with the base model without the toy stage, or (--against) with the same toy stage on another base."""
    gold = read(OUT / "toy_train_all.jsonl")
    ref_name = f"{against} + toy" if against else base_exp
    base_s, base_a, new_s, new_a, bases, preds = [], [], [], [], [], []
    for seed in seeds:
        pred = heldout(variant, seed, base_exp, gold)
        base = (heldout(variant, seed, against, gold) if against
                else load_pred(Path(f"runs/nordic/{base_exp}_s{seed}/scores_toy_train.jsonl"), gold))
        base_s.append(spearman(gold, base)); base_a.append(roc_auc(gold, base))
        new_s.append(spearman(gold, pred)); new_a.append(roc_auc(gold, pred))
        bases.append(base); preds.append(pred)
        print(f"seed {seed}: {ref_name} {base_s[-1]:.3f} ({base_a[-1]:.3f})  ->  {base_exp} + toy ({variant}) "
              f"held-out {new_s[-1]:.3f} ({new_a[-1]:.3f})")
    print(f"mean over {len(seeds)} seed(s), toy train Spearman (ROC-AUC): {ref_name} {np.mean(base_s):.3f} "
          f"({np.mean(base_a):.3f})  ->  {base_exp} + toy {np.mean(new_s):.3f} ({np.mean(new_a):.3f})")
    for name, metric in (("Spearman", spearman), ("ROC-AUC", roc_auc)):
        b = paired_bootstrap(gold, bases, preds, metric)   # resamples whole groups, as everywhere else
        print(f"{name} gain {b['diff']:+.3f}, 95% CI {b['ci'][0]:+.3f} to {b['ci'][1]:+.3f}, p = {b['p']:.3f}")


def final(variant: str, seed: int, base: str) -> None:
    exp = VARIANT_NAME[variant] if base == "e3" else f"{base}_toy"
    name = f"nordic_{exp}_s{seed}"
    cfg = config(variant, seed, (OUT / "toy_train_all.jsonl").as_posix(), f"runs/nordic/{exp}_s{seed}", base)
    Path(f"configs/{name}.yaml").write_text(
        f"# E8 ({variant} on {base}) on all 478 toy train texts, seed {seed}; made by experiments/toy_cv.py "
        f"(python -m experiments.toy_cv final --variant {variant} --seed {seed} --base {base})\n"
        + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"wrote configs/{name}.yaml; train and score with: bash experiments/run.sh {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["folds", "run", "score", "final"])
    ap.add_argument("--variant", choices=["mix", "stage2"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--base", default="e3",
                    help="finished experiment to add the toy data to (runs/nordic/<base>_s<seed>)")
    ap.add_argument("--against", help="score: compare with the same variant on this other base (e.g. e9kbbert)")
    args = ap.parse_args()
    if args.command == "folds":
        make_folds()
    elif args.command == "run":
        run(args.variant, args.seed, args.base)
    elif args.command == "score":
        score(args.variant, args.seeds, args.base, args.against)
    else:
        final(args.variant, args.seed, args.base)


if __name__ == "__main__":
    sys.exit(main())
