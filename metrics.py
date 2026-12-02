"""Evaluation metrics.

Graded by the assignment:
    spearman  - rank correlation between predicted and gold scores
    roc_auc   - how well the score separates `good` from `poor` texts

Diagnostics (to understand the model, not graded):
    spearman_poor  - rank correlation on poor texts only: does 1 error score above 3 errors?
    pair_accuracy  - within a group (a good text and its corrupted copies), how often the
                     good text scores higher; also broken down by error type
    false_alarms   - how good texts score, by length
    bootstrap_ci   - 95% confidence interval of any metric, resampling whole groups
"""

from collections import defaultdict
from collections.abc import Callable

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from data.error_types import error_types

Rows = list[dict]  # each row has at least `score` (gold) and `label`; optionally `group`, `error`, `text`


def spearman(rows: Rows, pred: np.ndarray) -> float:
    return float(spearmanr([r["score"] for r in rows], pred).statistic)


def roc_auc(rows: Rows, pred: np.ndarray) -> float:
    return float(roc_auc_score([r["label"] == "good" for r in rows], pred))


def spearman_poor(rows: Rows, pred: np.ndarray) -> float:
    """NaN when all poor texts share one gold score (e.g. DaLAJ: always exactly one error)."""
    idx = [i for i, r in enumerate(rows) if r["label"] == "poor"]
    gold = [rows[i]["score"] for i in idx]
    if len(set(gold)) < 2:
        return float("nan")
    return float(spearmanr(gold, pred[idx]).statistic)


def pair_accuracy(rows: Rows, pred: np.ndarray) -> dict[str, tuple[float, int]]:
    """Share of (good, poor) pairs from the same group where the good text scores higher.

    Ties count as half. Returns {"all": (accuracy, n_pairs), "<error type>": (...), ...}.
    A poor text with several error types counts once for each of its types.
    """
    groups = defaultdict(lambda: {"good": [], "poor": []})
    for i, r in enumerate(rows):
        groups[r["group"]][r["label"]].append(i)

    wins = defaultdict(list)
    for g in groups.values():
        for i in g["good"]:
            for j in g["poor"]:
                win = 1.0 if pred[i] > pred[j] else 0.5 if pred[i] == pred[j] else 0.0
                wins["all"].append(win)
                for t in set(rows[j].get("error_types") or error_types(rows[j].get("error"))):
                    wins[t].append(win)
    return {t: (float(np.mean(w)), len(w)) for t, w in sorted(wins.items(), key=lambda kv: np.mean(kv[1]))}


def false_alarms(rows: Rows, pred: np.ndarray, bins=(0, 10, 20, 10_000)) -> list[dict]:
    """For good texts in each length bin (in words): count, mean score, share scored below 0.5."""
    out = []
    lengths = np.array([len(r["text"].split()) for r in rows])
    good = np.array([r["label"] == "good" for r in rows])
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = good & (lengths >= lo) & (lengths < hi)
        if mask.any():
            out.append({"words": f"{lo}-{hi - 1}" if hi < 10_000 else f"{lo}+", "n": int(mask.sum()),
                        "mean_score": float(pred[mask].mean()), "below_0.5": float((pred[mask] < 0.5).mean())})
    return out


def _resamples(rows: Rows, n: int, seed: int):
    """Yield `n` bootstrap resamples as index lists, drawing whole groups with replacement.

    Drawing groups rather than single rows matters: a good text and its corrupted copies
    are not independent samples. Rows without a group are their own group.
    """
    members = defaultdict(list)
    for i, r in enumerate(rows):
        members[r.get("group", i)].append(i)
    clusters = list(members.values())

    rng = np.random.default_rng(seed)
    for _ in range(n):
        picked = rng.integers(len(clusters), size=len(clusters))
        idx = [i for c in picked for i in clusters[c]]
        if len({rows[i]["label"] for i in idx}) == 2:  # AUC needs both classes
            yield idx


def bootstrap_ci(rows: Rows, pred: np.ndarray, metric: Callable, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% confidence interval of `metric` (percentile method, cluster bootstrap)."""
    values = [metric([rows[i] for i in idx], pred[idx]) for idx in _resamples(rows, n, seed)]
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap(rows: Rows, pred_a, pred_b, metric: Callable, n: int = 1000, seed: int = 0) -> dict:
    """Is model B really better than model A on `metric`?

    Both models are scored on the SAME resamples, and we look at the difference B - A.
    If the 95% interval of the difference excludes 0, the difference is significant
    (roughly p < 0.05). `p` is the two-sided bootstrap p-value: twice the share of
    resamples where the difference falls on the other side of 0.

    pred_a / pred_b may also be lists of predictions from several training seeds (paired by
    position). The difference is then averaged over those seeds inside every resample. The
    interval still only covers test-set sampling: it is conditional on these particular trained
    models, because training runs are not resampled. Report the spread over seeds separately.
    """
    runs_a = pred_a if isinstance(pred_a, list) else [pred_a]
    runs_b = pred_b if isinstance(pred_b, list) else [pred_b]
    assert len(runs_a) == len(runs_b), "need the same number of runs (seeds) for A and B"

    def diff(sample, idx):
        return float(np.mean([metric(sample, b[idx]) - metric(sample, a[idx]) for a, b in zip(runs_a, runs_b)]))

    diffs = np.array([diff([rows[i] for i in idx], idx) for idx in _resamples(rows, n, seed)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    observed = diff(rows, np.arange(len(rows)))
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"diff": observed, "ci": (float(lo), float(hi)), "p": float(p),
            "significant": bool(lo > 0 or hi < 0)}
