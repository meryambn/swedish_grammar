"""Native-speaker check of the synthetic error rules: how many rule outputs are really ungrammatical?

    python -m experiments.native_check make                       # -> results/native_check/{sentences.txt,key.csv}
    python -m experiments.native_check score --incorrect 1,4,7 --unsure 12     # one native speaker's answers

`make` samples PER_RULE single-error sentences per rule from the synthetic dev set (short ones, so they
are quick to judge) plus N_CONTROLS correct sentences, shuffled, so the reader cannot tell which is which.
`score` reports, per rule, the share of outputs the speaker judged incorrect (the rule's precision), and
how many correct control sentences they flagged (a check that they are not just strict).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from random import Random

SOURCE = Path("data/out/synth_uniform_dev.jsonl")
OUT = Path("results/native_check")
PER_RULE, N_CONTROLS, MAX_WORDS = 4, 5, 15


def make(seed: int = 13) -> None:
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8")]
    short = [r for r in rows if len(r["text"].split()) <= MAX_WORDS]
    rng = Random(seed)
    by_rule = defaultdict(list)
    for r in short:
        if r["label"] == "poor" and r["n_errors"] == 1:
            by_rule[r["error_types"][0]].append(r)
    # every source sentence at most once, so the reader never sees two versions of one sentence
    used, items = set(), []
    for rule in sorted(by_rule):
        picked = 0
        for r in rng.sample(by_rule[rule], len(by_rule[rule])):
            if picked < PER_RULE and r["group"] not in used:
                used.add(r["group"])
                items.append(dict(r, rule=rule))
                picked += 1
    controls = [r for r in short if r["label"] == "good" and r["group"] not in used]
    items += [dict(r, rule="control (correct)") for r in rng.sample(controls, N_CONTROLS)]
    rng.shuffle(items)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sentences.txt").write_text("".join(f"{i}. {r['text']}\n" for i, r in enumerate(items, 1)), encoding="utf-8")
    with (OUT / "key.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "rule", "text", "edit"])
        for i, r in enumerate(items, 1):
            w.writerow([i, r["rule"], r["text"], r["error"] or ""])
    print(f"wrote {OUT / 'sentences.txt'} ({len(items)} sentences) and {OUT / 'key.csv'}")


def score(incorrect: set[int], unsure: set[int]) -> None:
    key = list(csv.DictReader((OUT / "key.csv").open(encoding="utf-8")))
    by_rule = defaultdict(lambda: [0, 0, 0])  # judged incorrect, judged correct, unsure
    for row in key:
        n = int(row["number"])
        by_rule[row["rule"]][0 if n in incorrect else 2 if n in unsure else 1] += 1
    print("| rule | judged incorrect | judged correct | unsure | precision |\n|---|---|---|---|---|")
    total = [0, 0]
    for rule, (bad, ok, uns) in sorted(by_rule.items()):
        judged = bad + ok
        if rule != "control (correct)":
            total[0] += bad
            total[1] += judged
        print(f"| {rule} | {bad} | {ok} | {uns} | {bad / judged:.0%} |" if judged else f"| {rule} | {bad} | {ok} | {uns} | n/a |")
    print(f"\nall rules: {total[0]}/{total[1]} = {total[0] / total[1]:.0%} of rule outputs judged ungrammatical"
          "\n(for the control row, 'judged incorrect' should be 0: those sentences are correct)")


def numbers(text: str) -> set[int]:
    return {int(x) for x in text.replace(" ", "").split(",") if x}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    s = sub.add_parser("score")
    s.add_argument("--incorrect", default="", help="comma-separated numbers the speaker marked incorrect")
    s.add_argument("--unsure", default="", help="comma-separated numbers the speaker was unsure about")
    args = ap.parse_args()
    if args.cmd == "make":
        make()
    else:
        score(numbers(args.incorrect), numbers(args.unsure))


if __name__ == "__main__":
    main()
