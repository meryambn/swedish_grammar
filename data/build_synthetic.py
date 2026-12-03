"""Make synthetic poor texts by corrupting correct DaLAJ sentences with rule-based errors.

    python -m data.build_synthetic --weights uniform --split train --n 15000      # E2
    python -m data.build_synthetic --weights toy     --split train --n 15000      # E4
    python -m data.build_synthetic --weights uniform --split train --n 15000 --length-match   # E3
    python -m data.build_synthetic --weights uniform --split dev --n 2000 --with-sources   # diagnostic dev set
    python -m data.build_synthetic --weights uniform --split train --n 1500 --length-match --clean-new   # E11 extra

--weights uniform : every error type equally often
--weights toy     : error types in the proportions of the toy data (results/toy_error_distribution.json)

The number of errors per text (1, 2 or 3) follows the toy data, and so does the score.
A corrupted text keeps the `group` of its source sentence, so the two always stay in one split.
--length-match makes the corrupted texts as long as the correct ones: without it, long sentences
are picked more often (they offer more places for an error), which teaches "long = bad".
--with-sources also writes the source sentences, so the file can be evaluated on its own
(pair accuracy per error type).
"""

import argparse
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from random import Random

from .build_dataset import OUT_DIR, SCALE_FILE, load_score_scale
from .corrupt import Corruptor


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def track_edit(old: list[str], new: list[str], untouched: list[bool]) -> list[bool] | None:
    """Which words of `new` are still unedited, or None if the edit changed an already edited word.

    Several errors in one text must sit on different words: 'sin' -> 'sitt' -> 'hans' is not two errors.
    """
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if op == "equal":
            out += untouched[i1:i2]
        elif not all(untouched[i1:i2]):
            return None
        else:
            out += [False] * (j2 - j1)
    return out


def type_weights(kind: str, types: list[str]) -> list[float]:
    if kind == "uniform":
        return [1.0] * len(types)
    share = json.loads(SCALE_FILE.read_text(encoding="utf-8"))["type_share"]
    return [share[t] for t in types]   # types the rules cannot make are left out, the rest renormalised


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", choices=["uniform", "toy"], required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, required=True, help="number of corrupted texts to make")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--with-sources", action="store_true")
    ap.add_argument("--length-match", action="store_true", help="match the length distribution of correct texts")
    ap.add_argument("--clean-new", action="store_true", help="E11: only errors from the 6 new rules")
    args = ap.parse_args()

    rng = Random(args.seed)
    records = read_jsonl(OUT_DIR / f"{args.split}.jsonl")
    sources = [r for r in records if r["label"] == "good"]
    train_good = [r["text"] for r in read_jsonl(OUT_DIR / "train.jsonl") if r["label"] == "good"]
    corruptor = Corruptor(train_good, new_rules=args.clean_new)   # compounds: train vocabulary only

    types = list(corruptor.rules)
    weights = type_weights(args.weights, types)
    if args.clean_new:
        weights = [w if t in corruptor.new_rules else 0.0 for t, w in zip(types, weights)]
    n_share = json.loads(SCALE_FILE.read_text(encoding="utf-8"))["n_errors_share"]
    n_values, n_weights = [int(k) for k in n_share], list(n_share.values())
    scale = load_score_scale()

    applicable = {t: [] for t in types}             # error type -> source sentences it can be applied to
    for i, r in enumerate(sources):
        for t in corruptor.applicable(r["text"]):
            applicable[t].append(i)

    # --length-match: a quota per length bin, in the proportions of the correct texts
    bins = (0, 5, 10, 15, 20, 25, 30, 10_000)
    def length_bin(text: str) -> int:
        return next(b for b in range(len(bins) - 1) if len(text.split()) < bins[b + 1])
    bin_share = Counter(length_bin(r["text"]) for r in sources)
    quota = {b: round(args.n * c / len(sources)) + 1 for b, c in bin_share.items()}
    filled = Counter()

    seen = {r["text"] for r in records}             # never create a text that already exists in the split
    out, used_sources = [], set()
    for _ in range(args.n * 20):                    # rare types run out of new outputs; stop trying eventually
        if len(out) == args.n:
            break
        first = rng.choices(types, weights)[0]
        src = rng.choice(applicable[first])
        text, done, descriptions = sources[src]["text"], [], []
        untouched = [True] * len(text.split())     # words no error has changed yet
        for k in range(rng.choices(n_values, n_weights)[0]):
            options = [t for t in ([first] if k == 0 else corruptor.applicable(text)) if t not in done
                       and weights[types.index(t)] > 0]
            if not options:
                break
            t = rng.choices(options, [weights[types.index(o)] for o in options])[0]
            result = corruptor.apply(text, t, rng)
            if result is None:
                break
            untouched_after = track_edit(text.split(), result[0].split(), untouched)
            if untouched_after is None:
                break                               # would edit a word an earlier error already changed
            (text, description), untouched = result, untouched_after
            done.append(t)
            descriptions.append(description)
        if not done or text in seen:
            continue
        if args.length_match:
            if filled[length_bin(text)] >= quota.get(length_bin(text), 0):
                continue                            # this length is already full
            filled[length_bin(text)] += 1
        seen.add(text)
        used_sources.add(src)
        out.append({"text": text, "label": "poor", "n_errors": len(done), "error": "; ".join(descriptions),
                    "error_types": done, "source": "synthetic", "group": sources[src]["group"],
                    "score": scale[min(len(done), max(scale))]})

    if args.with_sources:
        out = [dict(sources[i], source="dalaj") for i in sorted(used_sources)] + out
    suffixes = ["len"] * args.length_match + ["cleannew"] * args.clean_new
    name = "_".join(["synth", args.weights, *suffixes, args.split])
    for i, r in enumerate(out):
        r["id"] = f"{name}-{i}"
    path = OUT_DIR / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    poor = [r for r in out if r["label"] == "poor"]
    first_types = Counter(r["error_types"][0] for r in poor)
    print(f"wrote {path}: {len(poor)} corrupted texts from {len(used_sources)} sources"
          f"{' (+ sources)' if args.with_sources else ''}")
    words = lambda rs: sum(len(r["text"].split()) for r in rs) / len(rs)
    print(f"mean words: corrupted {words(poor):.1f}, correct sources in split {words(sources):.1f}")
    print("errors per text:", dict(sorted(Counter(r["n_errors"] for r in poor).items())))
    print("first error type:", {t: f"{c / len(poor):.1%}" for t, c in first_types.most_common()})


if __name__ == "__main__":
    main()
