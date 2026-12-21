"""Tiny synthetic two-sample tests without text, encoder weights or network access."""

import math

import numpy as np
import pytest

from src.evaluation.drift_semantic import classifier_test, mmd_test


def test_mmd_zero_on_identical_empirical_distributions() -> None:
    x = np.random.default_rng(17).normal(size=(24, 4)).astype(np.float32)
    result = mmd_test(x, x[::-1], n_permutations=99)
    assert result["mmd2"] == pytest.approx(0.0, abs=1e-14)
    assert result["mmd_p"] == 1.0


def test_pooled_bandwidth_and_biased_mmd_by_hand() -> None:
    x = np.array([[0], [1]], dtype=np.float32)
    y = np.array([[3], [7]], dtype=np.float32)

    # Sorted pair distances are 1, 2, 3, 4, 6, 7. Median distance is 3.5.
    def k(distance: int) -> float:
        return math.exp(-(distance**2) / (2 * 3.5**2))

    expected = (4 + 2 * (k(1) + k(4)) - 2 * (k(2) + k(3) + k(6) + k(7))) / 4
    result = mmd_test(x, y, n_permutations=19)
    assert result["bandwidth"] == pytest.approx(3.5)
    assert result["mmd2"] == pytest.approx(expected)


def test_ties_and_zero_bandwidth_fallback() -> None:
    x = np.ones((8, 3), dtype=np.float32)
    assert mmd_test(x, x, n_permutations=19) == {"mmd2": 0.0, "bandwidth": 1.0, "mmd_p": 1.0}
    assert classifier_test(x, x, n_permutations=19) == {"cv_auc": 0.5, "classifier_p": 1.0}
    y = x.copy()
    y[2, 1] += 3
    assert mmd_test(x, y, n_permutations=19)["bandwidth"] == 3.0


def test_separated_domains_and_p_value_resolution() -> None:
    # Identical within each group. Every between-group distance is 10.
    x = np.zeros((32, 1), dtype=np.float32)
    y = x + 10.0
    result = mmd_test(x, y, n_permutations=99)
    assert result["mmd2"] == pytest.approx(2 - 2 * math.exp(-0.5))
    assert result["mmd_p"] == 0.01
    classifier = classifier_test(x, y, n_permutations=99)
    assert classifier["cv_auc"] == 1.0
    assert classifier["classifier_p"] == 0.02  # two held-out folds, Bonferroni adjusted


def test_permutation_p_values_are_roughly_uniform_under_null() -> None:
    rng = np.random.default_rng(733)
    p_values = []
    for seed in range(100):
        x, y = rng.normal(size=(2, 20, 4)).astype(np.float32)
        p_values.append(mmd_test(x, y, seed=seed, n_permutations=99)["mmd_p"])
    assert 0.4 < np.mean(p_values) < 0.6
    counts, _ = np.histogram(p_values, bins=4, range=(0.0, 1.0))
    assert np.all((counts >= 10) & (counts <= 40))


def test_seeded_repeatability_and_validation() -> None:
    x, y = np.random.default_rng(4).normal(size=(2, 21, 8)).astype(np.float32)
    before = x.copy()
    for method in (classifier_test, mmd_test):
        result = method(x, y, seed=7, n_permutations=99)
        assert method(x, y, seed=7, n_permutations=99) == result
        np.testing.assert_array_equal(x, before)
        with pytest.raises(ValueError):
            method(x, y[1:])
        with pytest.raises(ValueError):
            method(x, y * np.nan)
        with pytest.raises(ValueError):
            method(x, y, n_permutations=0)
        with pytest.raises(ValueError):
            method(x, y, seed=-1)
