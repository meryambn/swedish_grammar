"""Round-trip translation (Swedish -> English -> Swedish) as a source of poor texts, for experiment E5.

    python -m data.build_roundtrip --n 5000 --judge runs/archive_modernbert/e2/best

Machine translation makes errors that no rule makes (odd word choice, broken structure), so its
output might be useful negatives. But much of it is just a grammatical paraphrase, so labelling it
all "poor" adds label noise. Two versions are written:

- roundtrip_all.jsonl       every output that differs from its source            (E5a)
- roundtrip_filtered.jsonl  only outputs the --judge model scores below 0.5     (E5b)

Each output keeps the group of its source sentence. The judge's score is stored as `judge_score`,
which also tells us how our model rates machine-translated Swedish.
"""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

from predict import score
from .build_dataset import OUT_DIR, load_score_scale
from .text_utils import normalize

MT = {  # Helsinki-NLP OPUS-MT (Apache-2.0), pinned revisions
    "sv-en": ("Helsinki-NLP/opus-mt-sv-en", "202cf6240046bd8b6d08c207ee751ffd630d7ba8"),
    "en-sv": ("Helsinki-NLP/opus-mt-en-sv", "cec444c9ac08a87fcfcd172f2e6be8e112fda53c"),
}


@torch.inference_mode()
def translate(texts: list[str], direction: str, device: str, batch_size: int = 64) -> list[str]:
    name, revision = MT[direction]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, revision=revision).to(device).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        generated = model.generate(**enc, num_beams=1, max_new_tokens=256)   # greedy: fast and deterministic
        out += tok.batch_decode(generated, skip_special_tokens=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5000, help="number of correct train sentences to translate")
    ap.add_argument("--judge", required=True, help="model used to filter outputs (E5b)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(line) for line in (OUT_DIR / "train.jsonl").open(encoding="utf-8")]
    sources = Random(args.seed).sample([r for r in rows if r["label"] == "good"], args.n)
    english = translate([r["text"] for r in sources], "sv-en", device)
    back = [normalize(t) for t in translate(english, "en-sv", device)]

    tok = AutoTokenizer.from_pretrained(args.judge)
    judge = AutoModelForSequenceClassification.from_pretrained(args.judge).to(device).eval()
    judge_src = score([r["text"] for r in sources], judge, tok, 64, 256)
    judge_back = score(back, judge, tok, 64, 256)

    existing = {r["text"] for r in rows}
    scale = load_score_scale()
    records = [{"text": t, "label": "poor", "n_errors": 1, "error": f"round trip of: {r['text']}",
                "error_types": ["roundtrip"], "source": "roundtrip", "group": r["group"], "score": scale[1],
                "judge_score": round(j, 4)}
               for r, t, j in zip(sources, back, judge_back) if t not in existing]
    for name, keep in [("roundtrip_all", records), ("roundtrip_filtered", [r for r in records if r["judge_score"] < 0.5])]:
        with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, r in enumerate(keep):
                f.write(json.dumps(dict(r, id=f"{name}-{i}"), ensure_ascii=False) + "\n")
        print(f"wrote {name}.jsonl: {len(keep)} texts")

    unchanged = sum(t in existing for t in back)
    print(f"\n{args.n} sources, {unchanged} came back unchanged (or already in the data)")
    print(f"judge score  sources: mean {np.mean(judge_src):.3f}, below 0.5: {np.mean(np.array(judge_src) < 0.5):.1%}")
    print(f"judge score  outputs: mean {np.mean([r['judge_score'] for r in records]):.3f}, "
          f"below 0.5: {np.mean([r['judge_score'] < 0.5 for r in records]):.1%}")


if __name__ == "__main__":
    main()
