"""Score Swedish texts for grammaticality (0 = ungrammatical, 1 = well-formed).

    python predict.py --input test.jsonl --output scores.jsonl [--model <folder or Hugging Face id>]

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": float in [0, 1]}.
--model is a local folder or a Hugging Face model id.
"""

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data.text_utils import normalize

DEFAULT_MODEL = "runs/nordic/e3len_s15/best"  # TODO: Hugging Face model id once published


@torch.inference_mode()
def score(texts: list[str], model, tok, batch_size: int, max_length: int) -> list[float]:
    device = next(model.parameters()).device
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch -> less padding
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(device)
        out = model(**enc).logits.squeeze(-1).float().clamp(0, 1)
        for i, s in zip(idx, out.tolist()):
            scores[i] = s
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, dtype=dtype).to(device).eval()

    texts = [normalize(r["text"]) for r in rows]   # same spacing convention as the training data
    scores = score(texts, model, tok, args.batch_size, args.max_length)
    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": round(s, 6)}) + "\n")


if __name__ == "__main__":
    main()
