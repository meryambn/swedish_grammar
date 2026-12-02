"""Fine-tune a Swedish encoder to predict the grammaticality score of a text.

    python train.py --config configs/nordic_e3_s14.yaml

The model is a standard Hugging Face sequence-classification model with one output,
trained as a regressor (mean squared error) on the gold score in [0, 1].
Every `eval_steps` it is scored on the dev set; the checkpoint with the best dev
Spearman is saved to <output_dir>/best.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


class ScoreDataset(torch.utils.data.Dataset):
    """Tokenized texts with their gold score as the regression label."""

    def __init__(self, paths: str | list[str], tokenizer, max_length: int):
        paths = [paths] if isinstance(paths, str) else paths
        rows = [json.loads(line) for path in paths for line in open(path, encoding="utf-8")]
        self.encodings = tokenizer([r["text"] for r in rows], truncation=True, max_length=max_length)
        self.scores = [float(r["score"]) for r in rows]

    def __len__(self) -> int:
        return len(self.scores)

    def __getitem__(self, i: int) -> dict:
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = self.scores[i]
        return item


def compute_metrics(eval_pred) -> dict:
    pred = np.clip(eval_pred.predictions.squeeze(-1), 0, 1)
    gold = eval_pred.label_ids
    return {"spearman": float(spearmanr(gold, pred).statistic),
            "roc_auc": float(roc_auc_score(gold > 0.5, pred))}  # good texts score ~0.95, poor ones <= 0.4


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))

    set_seed(cfg["seed"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # model_name may also be a local folder (e.g. a finished run, for a second training stage)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg.get("model_revision"))
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], revision=cfg.get("model_revision"), num_labels=1, problem_type="regression")
    train = ScoreDataset(cfg["train_files"], tok, cfg["max_length"])
    dev = ScoreDataset(cfg["dev_file"], tok, cfg["max_length"])

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # select_best: false keeps the final weights instead of the best checkpoint on dev (used for the short
    # second stage on toy data, where DaLAJ dev is not the target)
    select = cfg.get("select_best", True)
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        # memory savers for large models on small GPUs (same effective batch size, same result in theory)
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        per_device_eval_batch_size=cfg.get("eval_batch_size", 128),
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"],
        bf16=use_bf16,
        eval_strategy="steps" if select else "no",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps" if select else "no",
        save_steps=cfg["eval_steps"],
        save_total_limit=1,
        load_best_model_at_end=select,
        metric_for_best_model="spearman",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    trainer.train()

    trainer.save_model(str(out / "best"))
    tok.save_pretrained(str(out / "best"))
    history = [h for h in trainer.state.log_history if "eval_spearman" in h]
    (out / "eval_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    shutil.rmtree(out / "checkpoints", ignore_errors=True)  # best model is already in <out>/best
    if history:
        best = max(history, key=lambda h: h["eval_spearman"])
        print(f"best dev spearman {best['eval_spearman']:.4f} (AUC {best['eval_roc_auc']:.4f}) at step {best['step']}")


if __name__ == "__main__":
    main()
