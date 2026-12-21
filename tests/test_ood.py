"""Offline tests for OOD scores, validation thresholds and empirical operating points."""

from math import log

import numpy as np
import pytest

from src.evaluation.ood import detection, energy, flag_metrics, msp, threshold


def test_validation_threshold_rank_ties_and_small_samples() -> None:
    scores = np.arange(20, 0, -1, dtype=np.float64)
    assert threshold(scores) == 19.0
    assert (scores > threshold(scores)).mean() == 0.05
    scores[1] = 20.0
    assert threshold(scores) == 20.0
    assert not (scores > threshold(scores)).any()
    assert threshold(np.array([-3.0, -1.0, -2.0])) == -1.0
    assert threshold(np.arange(1, 101, dtype=np.float64), 0.29) == 71.0


def test_hand_computed_msp_and_energy() -> None:
    p = np.array([[0.4, 0.2, 0.2, 0.2], [0.25, 0.25, 0.25, 0.25]])
    np.testing.assert_allclose(msp(p), [0.6, 0.75])
    # At T=2 the first row contributes 2+1+1+1. The second tests numerical stability.
    logits = np.array([[2.0 * log(2), 0.0, 0.0, 0.0], [2000.0] * 4])
    np.testing.assert_allclose(energy(logits, 2.0), [-2 * log(5), -2000 - 2 * log(4)])
    # An additive shift preserves probabilities but changes energy.
    np.testing.assert_allclose(energy(logits + 3, 2.0), energy(logits, 2.0) - 3)


def test_auroc_and_fpr95_perfect_identical_and_reversed() -> None:
    clean = np.arange(20, dtype=np.float64)
    shift = clean + 20.0
    assert detection(clean, shift) == {"auroc": 1.0, "fpr95": 0.0}
    assert detection(shift, clean) == {"auroc": 0.0, "fpr95": 1.0}
    assert detection(clean, clean) == pytest.approx({"auroc": 0.5, "fpr95": 0.95})
    ties = np.ones(20)
    assert detection(ties, ties) == {"auroc": 0.5, "fpr95": 1.0}


def test_fpr95_includes_tied_scores_without_interpolation() -> None:
    # To flag 19/20 positives, all ties at 2 must enter, including two negatives.
    clean = np.array([0.0, 2.0, 2.0, 3.0])
    shifted = np.array([1.0, 2.0, 2.0] + [4.0] * 17)
    assert detection(clean, shifted)["fpr95"] == 0.75


def test_error_recall_denominator_and_cutoff_ties() -> None:
    p = np.full((4, 4), 0.25)
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    # All predict class 0. Only the third of three mistakes is flagged.
    result = flag_metrics(scores, 2.0, p, np.array([1, 2, 3, 0]))
    assert result == {"flagged_rate": 0.5, "error_recall": 1 / 3}
    perfect = flag_metrics(scores, 2.0, p, np.zeros(4, dtype=np.int64))
    assert perfect == {"flagged_rate": 0.5, "error_recall": None}


def test_determinism_and_no_mutation() -> None:
    rng = np.random.default_rng(42)
    validation, clean, shifted = rng.normal(size=(3, 40))
    before = validation.copy()
    assert threshold(validation) == threshold(validation[::-1])
    assert detection(clean, shifted) == detection(clean[::-1], shifted[::-1])
    np.testing.assert_array_equal(validation, before)


def test_invalid_inputs_are_rejected() -> None:
    probabilities = np.full((1, 4), 0.25)
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            energy(probabilities, bad)
        with pytest.raises(ValueError):
            threshold(np.ones(2), bad)
    with pytest.raises(ValueError):
        threshold(np.ones(2), 1.0)
    with pytest.raises(ValueError):
        msp(probabilities * 2.0)
    with pytest.raises(ValueError):
        energy(np.zeros((2, 3)), 1.0)
    with pytest.raises(ValueError):
        detection(np.array([]), np.ones(2))
    with pytest.raises(ValueError):
        detection(np.ones(2), np.array([np.nan]))
    with pytest.raises(ValueError):
        flag_metrics(np.ones(2), 1.0, probabilities, np.array([0]))
    with pytest.raises(ValueError):
        flag_metrics(np.ones(1), 1.0, probabilities, np.array([4]))
