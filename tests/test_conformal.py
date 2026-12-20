"""Offline checks for finite-sample conformal sets and review decisions."""

from typing import Literal

import numpy as np
import pytest

from src.evaluation.conformal import (
    calibrate,
    metrics,
    predict_sets,
    quantile,
    scores,
    validation_halves,
)


def test_finite_sample_rank_and_boundary() -> None:
    values = np.array([0.8, 0.1, 0.6, 0.2])
    # Rank ceil(5 * 0.6) = 3 in sorted order, with no interpolation.
    assert quantile(values, 0.4) == 0.6
    assert quantile(values, 0.1) == 1.0  # Rank 5 exceeds four calibration rows.
    # Binary floating-point gives 10 * (1 - 0.7) just above the exact rank 3.
    assert quantile(np.arange(1, 10) / 10, 0.7) == 0.3


def test_known_scores_and_inclusive_aps_ties() -> None:
    p = np.array([[0.125, 0.5, 0.125, 0.25], [0.25, 0.25, 0.25, 0.25]])
    labels = np.array([0, 3])
    np.testing.assert_array_equal(scores(p, "lac"), 1 - p)
    expected = [[0.875, 0.5, 1.0, 0.75], [0.25, 0.5, 0.75, 1.0]]
    np.testing.assert_array_equal(scores(p, "aps"), expected)
    assert calibrate(p, labels, "lac", 0.7) == 0.75
    assert calibrate(p, labels, "aps", 0.7) == 0.875
    mask, review = predict_sets(p, "aps", 0.5)
    np.testing.assert_array_equal(mask, [[False, True, False, False], [True, True, False, False]])
    np.testing.assert_array_equal(review, [False, True])


def test_empty_singleton_and_multiple_labels() -> None:
    p = np.array(
        [
            [0.25, 0.25, 0.25, 0.25],
            [0.5, 0.125, 0.375, 0.0],
            [0.125, 0.5, 0.25, 0.125],
            [0.5, 0.25, 0.125, 0.125],
        ]
    )
    labels = np.array([0, 2, 1, 3])
    mask, review = predict_sets(p, "lac", 0.625)
    np.testing.assert_array_equal(mask.sum(axis=1), [0, 2, 1, 1])
    np.testing.assert_array_equal(review, [True, True, False, False])
    result = metrics(p, labels, "lac", 0.625)
    assert result["coverage"] == result["singleton_rate"] == result["review_rate"] == 0.5
    assert result["empty_rate"] == result["multi_rate"] == 0.25
    assert result["mean_set_size"] == 1
    assert result["accepted_accuracy"] == 0.5
    assert result["coverage_world"] == result["coverage_sci_tech"] == 0
    assert result["coverage_sports"] == result["coverage_business"] == 1

    # The two-label set contains Business, but its top prediction is World.
    relaxed = metrics(p, labels, "lac", 0.625, max_set_size=2)
    assert relaxed["review_rate"] == 0.25
    assert relaxed["multi_rate"] == 0.25
    assert relaxed["accepted_accuracy"] == pytest.approx(1 / 3)
    empty = metrics(p[:1], labels[:1], "lac", 0.625)
    assert empty["accepted_accuracy"] is None and empty["coverage_business"] is None


def test_validation_halves_are_seeded_and_disjoint() -> None:
    fit, check = validation_halves(11, 42)
    assert (len(fit), len(check)) == (5, 6)
    np.testing.assert_array_equal(np.sort(np.concatenate((fit, check))), np.arange(11))
    for first, second in zip((fit, check), validation_halves(11, 42), strict=True):
        np.testing.assert_array_equal(first, second)
    assert set(fit) != set(validation_halves(11, 43)[0])


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_exchangeable_coverage(method: Literal["lac", "aps"]) -> None:
    rng = np.random.default_rng(1729)
    p = rng.dirichlet(np.ones(4), size=8192)
    labels = (rng.random((len(p), 1)) > p.cumsum(axis=1)).sum(axis=1, dtype=np.int64)
    threshold = calibrate(p[:4096], labels[:4096], method, 0.1)
    result = metrics(p[4096:], labels[4096:], method, threshold)
    assert result["coverage"] == pytest.approx(0.9, abs=0.025)
    assert result == metrics(p[4096:], labels[4096:], method, threshold)


def test_reject_invalid_calibration_inputs() -> None:
    for alpha in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError):
            quantile(np.array([0.1]), alpha)
    with pytest.raises(ValueError):
        quantile(np.array([]), 0.1)
    p = np.full((1, 4), 0.25)
    with pytest.raises(ValueError):
        calibrate(p, np.array([-1]), "lac", 0.1)
    with pytest.raises(ValueError):
        scores(p * 2, "aps")
    with pytest.raises(ValueError):
        predict_sets(p, "lac", 0.5, max_set_size=0)
