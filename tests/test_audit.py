"""Tiny paired out-of-fold probability fixtures for the label-quality audit."""

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.audit import audit_scores
from src.evaluation.metrics import LABELS


def test_planted_error_clean_rows_and_two_model_agreement() -> None:
    labels = np.array([0, 1, 2, 3, 2, 2])
    a = np.array(
        [
            [0.90, 0.04, 0.03, 0.03],
            [0.01, 0.89, 0.04, 0.06],
            [0.01, 0.02, 0.96, 0.01],
            [0.03, 0.05, 0.03, 0.89],
            [0.01, 0.01, 0.03, 0.95],  # Sci/Tech article recorded as Business.
            [0.01, 0.01, 0.03, 0.95],  # The independent view disagrees here.
        ]
    )
    b = a.copy()
    b[4] = [0.01, 0.01, 0.09, 0.89]
    b[5] = [0.95, 0.01, 0.03, 0.01]
    original = [v.copy() for v in (labels, a, b)]
    rows, summary = audit_scores(labels, a, b)
    assert rows.train_id.tolist() == [4]
    row = rows.iloc[0]
    assert (row.given_label, row.suggested_label) == ("Business", "Sci/Tech")
    assert row.score == pytest.approx(0.94)
    assert row.baseline_self_confidence == 0.03 and row.embed_lr_self_confidence == 0.09
    assert row.baseline_suggested_probability == 0.95 and row.embed_lr_suggested_probability == 0.89
    assert row.models_agree == "baseline+embed_lr"
    assert summary["n"] == 6 and summary["flagged"] == 1
    assert summary["pair_counts"][2][3] == 1 and summary["pair_counts"][3][2] == 0
    for before, after in zip(original, (labels, a, b), strict=True):
        np.testing.assert_array_equal(before, after)


def test_flag_thresholds_and_deterministic_tie_breaking() -> None:
    labels = np.zeros(5, dtype=np.int64)
    a = np.array(
        [
            [0.20, 0.70, 0.05, 0.05],  # Strict self-confidence bound.
            [0.10, 0.70, 0.10, 0.10],  # Inclusive agreement bound.
            [0.05, 0.69, 0.13, 0.13],  # Insufficient alternative confidence.
            [0.10, 0.70, 0.10, 0.10],
            [0.02, 0.92, 0.03, 0.03],
        ]
    )
    b = np.tile([0.10, 0.80, 0.05, 0.05], (len(labels), 1))
    expected, summary = audit_scores(labels, a, b)
    assert expected.train_id.tolist() == [4, 1, 3]
    again, repeated = audit_scores(labels, a, b)
    pd.testing.assert_frame_equal(again, expected)
    assert repeated == summary
    swapped, _ = audit_scores(labels, b, a)
    assert swapped.train_id.tolist() == [4, 1, 3]
    stricter, _ = audit_scores(labels, a, b, agreement=0.85)
    assert stricter.empty and stricter.columns.tolist() == expected.columns.tolist()
    looser, _ = audit_scores(labels, a, b, self_confidence=0.21, agreement=0.69)
    assert len(looser) == len(labels)


def test_confident_joint_counts_calibration_and_class_noise() -> None:
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 2, 3])
    p = np.array(
        [
            [0.8, 0.1, 0.05, 0.05],
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.8, 0.05, 0.05],
            [0.4, 0.4, 0.1, 0.1],
            [0.4, 0.4, 0.1, 0.1],
            [0.1, 0.75, 0.1, 0.05],
            [0.1, 0.75, 0.1, 0.05],
            [0.1, 0.05, 0.8, 0.05],
            [0.1, 0.05, 0.05, 0.8],
        ]
    )
    _, stats = audit_scores(labels, p, p)
    assert stats["class_thresholds"] == pytest.approx(
        dict(zip(LABELS, [0.5, 0.75, 0.8, 0.8], strict=True))
    )
    assert stats["unassigned"] == 2
    # Two confident World rows and one Sports row extrapolate to 3 and 2 out of 5.
    assert stats["raw_confident_joint"][0] == [2, 1, 0, 0]
    assert stats["confident_joint"] == [[3, 2, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert stats["noise_rate_by_class"] == {"World": 0.4, "Sports": 0, "Business": 0, "Sci/Tech": 0}
    assert stats["noise_rate"] == pytest.approx(2 / 9)
    # Changing the review queue thresholds cannot change estimated class noise.
    empty, stricter = audit_scores(labels, p, p, agreement=0.99)
    assert empty.empty and stricter["confident_joint"] == stats["confident_joint"]


def test_tied_winners_and_missing_evidence_are_not_assigned() -> None:
    p = np.full((4, 4), 0.25)
    labels = np.arange(4)
    rows, stats = audit_scores(labels, p, p, self_confidence=0.30, agreement=0.20)
    assert rows.empty and stats["unassigned"] == 4
    assert stats["noise_rate"] is None
    assert stats["noise_rate_by_class"] == dict.fromkeys(LABELS)
    _, partial = audit_scores(labels[:2], p[:2], p[:2])
    assert partial["class_thresholds"]["Business"] is None
    json.dumps(partial, allow_nan=False)


def test_invalid_probabilities_labels_and_cutoffs_fail_closed() -> None:
    p = np.eye(4)
    y = np.arange(4)
    for bad in (p[:-1], p[:, :-1], p * 2, p * np.nan, p - 0.1):
        with pytest.raises(ValueError):
            audit_scores(y, bad, p)
        with pytest.raises(ValueError):
            audit_scores(y, p, bad)
    for bad_y in (y - 1, y + 1, y[:, None], y.astype(float), y[:0]):
        with pytest.raises(ValueError):
            audit_scores(bad_y, p, p)
    for bad_threshold in (-0.01, 1.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            audit_scores(y, p, p, self_confidence=bad_threshold)
        with pytest.raises(ValueError):
            audit_scores(y, p, p, agreement=bad_threshold)
