"""Time predict.py the way the starter's evaluate.py does (the whole run, including model loading).

    python -m experiments.speed --model runs/nordic/e3_s14/best                      # one model
    python -m experiments.speed --model runs/nordic/e3_s1{3,4,5}/best --device cpu   # average of three
    python -m experiments.speed --model <...> --input data/out/test.jsonl            # a larger input

Runs predict.py --repeats times (after one untimed warm-up run that fills the disk cache) and prints the
median time and samples per minute.
"""

import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--input", default="data/raw/starter/data/test.jsonl")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    env = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"   # an empty value does not hide the GPU on Windows
    n = sum(1 for line in open(args.input, encoding="utf-8") if line.strip())
    out = os.path.join(tempfile.mkdtemp(), "scores.jsonl")
    cmd = [sys.executable, "predict.py", "--input", args.input, "--output", out, "--model", *args.model]

    times = []
    for i in range(args.repeats + 1):
        start = time.perf_counter()
        subprocess.run(cmd, env=env, check=True, stderr=subprocess.DEVNULL)
        if i:   # run 0 is the warm-up
            times.append(time.perf_counter() - start)
    t = statistics.median(times)
    print(f"{len(args.model)} model(s), {n} texts, {args.device}: median {t:.1f} s -> {n / t * 60:,.0f} samples/min "
          f"(runs: {', '.join(f'{x:.1f}' for x in times)})")


if __name__ == "__main__":
    main()
