"""Offline safeguards for the CUDA replay and the synthetic word-order control."""

from collections import Counter

import numpy as np
import pytest

from src.evaluation.ood_cache import check_inputs, check_probabilities, shuffle_words


def test_shuffle_is_seeded_and_preserves_each_articles_words() -> None:
    rows = ["", "alone", "one two two three four five six seven", "A!\tB? C. D E F G H I"]
    original = rows.copy()
    shuffled = shuffle_words(rows, 42)
    assert rows == original
    assert shuffled != shuffle_words(rows, 43)
    assert shuffled == shuffle_words(rows, 42)
    for before, after in zip(rows, shuffled, strict=True):
        assert Counter(before.split()) == Counter(after.split())


def test_replay_checks_all_probabilities_with_validation_temperature() -> None:
    saved = np.array([[0.1, 0.4, 0.3, 0.2], [0.97, 0.01, 0.01, 0.01]])
    logits = 2.0 * np.log(saved)
    assert check_probabilities(logits, 2.0, saved) == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(ValueError):
        check_probabilities(logits, 1.0, saved)

    # Only the high-probability cell exceeds 1e-5. A relative allowance would mask it.
    changed = saved.copy()
    changed[1] += [-1.2e-5, 4e-6, 4e-6, 4e-6]
    with pytest.raises(ValueError):
        check_probabilities(logits, 2.0, changed)


def test_replay_includes_exact_absolute_tolerance() -> None:
    logits = np.array([[0.0, 0.0, -1000.0, -1000.0]])
    saved = np.array([[0.5 - 5e-6, 0.5 - 5e-6, 1e-5, 0.0]])
    assert check_probabilities(logits, 1.0, saved) == 1e-5


def test_replay_rejects_broadcasting_and_nonfinite_values() -> None:
    logits = np.zeros((2, 4))
    saved = np.full((2, 4), 0.25)
    with pytest.raises(ValueError):
        check_probabilities(logits, 1.0, saved[:1])
    with pytest.raises(ValueError):
        check_probabilities(logits, 1.0, saved * np.nan)
    logits[0, 0] = np.nan
    with pytest.raises(ValueError):
        check_probabilities(logits, 1.0, saved)


def test_input_verification_checks_perturbations_and_huffpost_order() -> None:
    hashes = {"headline": "first", "truncate_wordpiece_16": "tokens", "typos_0.05": "noise"}
    ids = {"headline": "test-order", "huffpost_full": "mapped-order"}
    index = {"input_sha256": hashes.copy(), "ids_sha256": ids.copy()}
    check_inputs(hashes, ids, index)
    with pytest.raises(ValueError):
        check_inputs({**hashes, "truncate_wordpiece_16": "changed"}, ids, index)
    with pytest.raises(ValueError):
        check_inputs({"headline": "first"}, ids, index)
    with pytest.raises(ValueError):
        check_inputs(hashes, {**ids, "huffpost_full": "reordered"}, index)
