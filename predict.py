"""Score Swedish texts for grammaticality (0 = ungrammatical, 1 = well-formed).

    python predict.py --input test.jsonl --output scores.jsonl [--model <folder or Hugging Face id> ...]

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": float in [0, 1]}.
--model is a local folder or a Hugging Face model id; with several, their scores are averaged. By default the
published final model is downloaded from Hugging Face at a pinned revision, so later changes to that
repository cannot change the results.

BERT models run through bert_scorer.py (plain PyTorch, same weights and scores), which avoids the seconds it
takes to import `transformers`; other models (e.g. ELECTRA) are loaded with `transformers`.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from bert_scorer import BertScorer, is_bert
from data.text_utils import normalize

DEFAULT_MODEL = "mimibn/swedish-grammar-kbbert"     # final model: KB-BERT, E11 + toy stage, seed 15
DEFAULT_REVISION = "7a072d7136c3917167280d599fa8a733b178912b"


def local_folder(name: str) -> Path:
    if Path(name).is_dir():
        return Path(name)
    revision = DEFAULT_REVISION if name == DEFAULT_MODEL else None
    # a plain folder (local_dir) instead of the default cache layout, which needs symlinks that Windows
    # refuses without special rights; under the Hugging Face cache directory (HF_HOME), reused on later runs
    cache = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    folder = Path(cache) / "local" / name.replace("/", "--") / (revision or "main")
    done = folder / ".download_complete"
    if revision and done.exists():   # a pinned revision never changes: no need to ask the Hub again
        return folder
    from huggingface_hub import snapshot_download   # imported only when something has to be downloaded
    snapshot_download(name, revision=revision, local_dir=folder)
    if revision:
        done.touch()
    return folder


class TransformersScorer:
    """Any sequence-classification model with one output, via `transformers` (slower to import)."""

    def __init__(self, folder: Path, device: str, dtype: torch.dtype, max_length: int):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=dtype).to(device).eval()
        self.device, self.max_length = device, max_length

    def n_truncated(self, texts: list[str]) -> int:
        return sum(len(ids) > self.max_length for ids in self.tok(texts)["input_ids"])

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> list[float]:
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_length,
                       return_tensors="pt").to(self.device)
        return self.model(**enc).logits.squeeze(-1).float().clamp(0, 1).tolist()


def score(texts: list[str], scorer, batch_size: int) -> list[float]:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch -> less padding
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        for i, s in zip(idx, scorer([texts[i] for i in idx])):
            scores[i] = s
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", nargs="+", default=[DEFAULT_MODEL],
                    help="one or more models; with several, their scores are averaged")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    folders = [local_folder(m) for m in args.model]
    scorers = [(BertScorer if is_bert(f) else TransformersScorer)(f, device, dtype, args.max_length)
               for f in folders]

    texts = [normalize(r["text"]) for r in rows]   # same spacing convention as the training data
    n_long = scorers[0].n_truncated(texts)
    n_empty = sum(not t for t in texts)
    if n_long or n_empty:   # the model was trained on single sentences; warn instead of failing
        print(f"warning: {n_long} text(s) longer than {args.max_length} tokens are cut off; "
              f"{n_empty} empty text(s) get score 0", file=sys.stderr)
    per_model = [score(texts, s, args.batch_size) for s in scorers]
    scores = [sum(s) / len(s) if t else 0.0 for t, s in zip(texts, zip(*per_model))]
    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": round(s, 6)}) + "\n")


if __name__ == "__main__":
    main()
