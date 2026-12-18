"""Offline, row-aligned fixtures for paired and independent robustness intervals."""

import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.evaluation.metrics import LABELS, K, paired_bootstrap
from src.evaluation.robustness_metrics import Predictions, macro_f1, summarize


def test_drop_and_deterministic_paired_interval() -> None:
    truth = np.tile(np.arange(K), 6)
    shifted = truth.copy()
    shifted[::3] = (shifted[::3] + 1) % K
    runs = {42: {"clean": Predictions(truth, truth), "headline": Predictions(truth, shifted)}}
    result = summarize(runs, draws=67, seed=1729)
    assert result == summarize(runs, draws=67, seed=1729)
    clean, cut = result
    assert clean["ci_method"] is clean["ci_low"] is clean["ci_high"] is None
    assert clean["macro_f1"] == clean["accuracy"] == 1
    assert clean["drop"] == 0
    assert cut["n"] == 24 and cut["n_runs"] == 1
    assert cut["aggregation"] == "single" and cut["macro_f1_std"] is None
    assert cut["accuracy"] == pytest.approx(2 / 3)
    assert cut["drop"] == pytest.approx(1 - f1_score(truth, shifted, average="macro"))
    assert cut["ci_method"] == "paired"
    draws = -paired_bootstrap(truth, truth, shifted[None], 67, 1729)[1:, 0]
    assert [cut["ci_low"], cut["ci_high"]] == pytest.approx(np.quantile(draws, [0.025, 0.975]))
    assert cut != summarize(runs, draws=67, seed=42)[1]
    json.dumps(result, allow_nan=False)


def test_correlated_seed_drops_cancel_within_every_draw() -> None:
    truth = np.tile(np.arange(K), 2)
    correct = Predictions(truth, truth)
    wrong = Predictions(truth, (truth + 1) % K)
    runs = {
        43: {"clean": wrong, "truncate_16": correct},
        42: {"clean": correct, "truncate_16": wrong},
    }
    _, cut = summarize(runs, draws=100, seed=71)
    assert cut["seeds"] == [42, 43] and cut["n_runs"] == 2
    assert cut["aggregation"] == "mean ± std"
    assert cut["macro_f1"] == cut["accuracy"] == 0.5
    assert cut["macro_f1_std"] == pytest.approx(np.sqrt(0.5))
    assert cut["drop_std"] == pytest.approx(np.sqrt(2.0))
    assert [s["drop"] for s in cut["per_seed"]] == [1, -1]
    assert cut["ci_low"] == cut["drop"] == cut["ci_high"] == 0


def test_external_intervals_are_independent_even_for_identical_predictions() -> None:
    truth = np.tile(np.arange(K), 5)
    shifted = truth.copy()
    shifted[::3] = (shifted[::3] + 2) % K
    runs = {
        42: {
            "clean": Predictions(truth, shifted),
            "typos_0.01": Predictions(truth, shifted),
            "huffpost_full": Predictions(truth, shifted, np.arange(len(truth))),
        }
    }
    result = summarize(runs, draws=300, seed=9)
    assert result == summarize(runs, draws=300, seed=9)
    _, paired, external = result
    assert paired["ci_low"] == paired["ci_high"] == 0
    assert external["ci_method"] == "independent"
    assert external["ci_low"] < 0 == external["drop"] < external["ci_high"]
    assert external["balanced_n"] == external["n"] == 20
    assert external["balanced_macro_f1"] == external["macro_f1"]
    assert external["confusion_columns"] == list(LABELS)


def test_external_balance_per_class_and_invalid_answers() -> None:
    truth = np.array([0, 1, 2, 3, 0, 0])
    predicted = np.array([0, 1, 2, 3, K, 1])
    clean = Predictions(np.arange(K), np.arange(K))
    hp = Predictions(truth, predicted, np.arange(K))
    runs = {42: {"clean": clean, "huffpost_full": hp}}
    _, external = summarize(runs, draws=30, seed=123)
    expected = f1_score(truth, predicted, labels=range(K), average=None)
    assert external["per_class_f1"] == pytest.approx(dict(zip(LABELS, expected, strict=True)))
    assert external["macro_f1"] == macro_f1(truth, predicted) == pytest.approx(expected.mean())
    assert external["balanced_macro_f1"] == 1 and external["balanced_n"] == 4
    assert external["confusion_columns"] == [*LABELS, "Unparseable"]
    assert external["confusion_matrix"][0] == [1, 1, 0, 0, 1]
    runs[43] = {"clean": clean, "huffpost_full": Predictions(truth, truth, np.arange(K))}
    _, multi = summarize(runs, draws=30, seed=123)
    assert multi["confusion_aggregation"] == "mean counts across seeds"
    assert multi["confusion_matrix"][0] == [2, 0.5, 0, 0, 0.5]
    assert multi["per_seed"][1]["confusion_matrix"][0] == [3, 0, 0, 0, 0]
    assert multi["macro_f1"] == pytest.approx((1 + expected.mean()) / 2)


def test_reject_missing_or_misaligned_observations() -> None:
    truth = np.arange(K)
    ref = Predictions(truth, truth)
    swapped = Predictions(truth[::-1], truth)
    for invalid in (np.array([], dtype=int), np.array([-1, 0, 1, 2]), truth + 2):
        with pytest.raises(ValueError, match="aligned"):
            macro_f1(truth, invalid)
    with pytest.raises(ValueError, match="clean"):
        summarize({}, draws=10, seed=1)
    with pytest.raises(ValueError, match="bootstrap"):
        summarize({42: {"clean": ref}}, draws=0, seed=1)
    with pytest.raises(ValueError, match="same set"):
        summarize({42: {"clean": ref}, 43: {"clean": ref, "headline": ref}}, draws=5, seed=1)
    with pytest.raises(ValueError, match="order"):
        summarize({42: {"clean": ref, "headline": swapped}}, draws=5, seed=1)
    with pytest.raises(ValueError, match="across seeds"):
        summarize({42: {"clean": ref}, 43: {"clean": swapped}}, draws=5, seed=1)
    for subset in (None, np.array([1, 1, 2, 3]), np.arange(3), np.arange(5)):
        external = Predictions(truth, truth, subset)
        with pytest.raises(ValueError, match="class-balanced"):
            summarize({42: {"clean": ref, "huffpost_full": external}}, draws=5, seed=1)
