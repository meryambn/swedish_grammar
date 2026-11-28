"""The metrics on tiny hand-made cases whose answers are obvious.

    python -m pytest tests
"""

import numpy as np
import pytest

from data.text_utils import normalize
from metrics import false_alarms, pair_accuracy, paired_bootstrap, roc_auc, spearman, spearman_poor

# 20 groups: a good text (0.95) and its corrupted copy (0.39 with one error, 0.22 with two)
ROWS = []
for g in range(20):
    ROWS.append({"group": g, "label": "good", "score": 0.95, "text": "kort mening " * (1 + g % 3), "error_types": []})
    ROWS.append({"group": g, "label": "poor", "score": 0.39 if g % 2 else 0.22, "text": "kort mening",
                 "error_types": ["gender"] if g % 2 else ["gender", "verb_form"]})
GOLD = np.array([r["score"] for r in ROWS])


def test_perfect_predictions():
    assert spearman(ROWS, GOLD) == pytest.approx(1.0)
    assert roc_auc(ROWS, GOLD) == 1.0
    assert spearman_poor(ROWS, GOLD) == pytest.approx(1.0)
    assert pair_accuracy(ROWS, GOLD)["all"] == (1.0, 20)


def test_reversed_predictions():
    assert roc_auc(ROWS, -GOLD) == 0.0
    assert pair_accuracy(ROWS, -GOLD)["all"] == (0.0, 20)


def test_pair_accuracy_counts_ties_as_half_and_splits_by_type():
    acc = pair_accuracy(ROWS, np.full(len(ROWS), 0.5))
    assert acc["all"] == (0.5, 20)
    assert acc["verb_form"] == (0.5, 10)       # only the two-error texts have verb_form


def test_spearman_poor_is_nan_when_all_poor_scores_are_equal():
    rows = [dict(r, score=0.39) if r["label"] == "poor" else r for r in ROWS]
    assert np.isnan(spearman_poor(rows, GOLD))


def test_false_alarms_by_length():
    pred = np.where([r["label"] == "good" for r in ROWS], 0.3, 0.1)   # every good text below 0.5
    assert all(b["below_0.5"] == 1.0 for b in false_alarms(ROWS, pred))


def test_paired_bootstrap_same_model_is_not_significant():
    pred = GOLD + np.random.default_rng(0).normal(0, 0.3, len(GOLD))
    r = paired_bootstrap(ROWS, pred, pred, roc_auc, n=200)
    assert r["diff"] == 0 and not r["significant"]


def test_paired_bootstrap_detects_a_clearly_better_model():
    noisy = GOLD + np.random.default_rng(0).normal(0, 0.5, len(GOLD))
    r = paired_bootstrap(ROWS, noisy, GOLD, roc_auc, n=200)
    assert r["diff"] > 0 and r["significant"]


def test_paired_bootstrap_averages_over_seeds():
    a, b = GOLD - 0.1, GOLD + 0.1
    one = paired_bootstrap(ROWS, a, b, spearman, n=50)
    two = paired_bootstrap(ROWS, [a, a], [b, b], spearman, n=50)
    assert one["diff"] == pytest.approx(two["diff"])


def test_normalize_spacing():
    assert normalize("Hej  ,jag heter  Anna .") == "Hej, jag heter Anna."
