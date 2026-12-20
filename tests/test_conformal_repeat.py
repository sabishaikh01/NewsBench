"""Reproducible half-split checks on synthetic probability tables."""

from typing import NamedTuple

import numpy as np
import pytest

from src.evaluation.conformal import Method, calibrate, metrics
from src.evaluation.conformal_repeat import repeated_coverage, stratified_halves
from src.evaluation.metrics import Floats, Ints


class _Rows(NamedTuple):
    probabilities: Floats
    labels: Ints


def test_shared_stratified_plan() -> None:
    labels = np.repeat(np.arange(4, dtype=np.int64), [5, 10, 22, 6])
    plan = stratified_halves(labels, 1729)
    assert len(plan) == len({tuple(sorted(fit)) for fit, _ in plan}) == 20
    for i, (fit, check) in enumerate(plan):
        assert (len(fit), len(check)) == (21, 22)
        np.testing.assert_array_equal(np.sort(np.concatenate((fit, check))), np.arange(len(labels)))
        counts = np.bincount(labels[fit]) - np.bincount(labels[check])
        assert np.abs(counts).max() == 1
        same_fit, same_check = stratified_halves(labels, 1729 + i, repeats=1)[0]
        np.testing.assert_array_equal(fit, same_fit)
        np.testing.assert_array_equal(check, same_check)


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_split_and_training_seed_spreads(method: Method) -> None:
    rng = np.random.default_rng(12)
    val_y = np.tile(np.arange(4, dtype=np.int64), 12)
    test_y = val_y[:20]
    samples = {
        seed: (
            _Rows(rng.dirichlet(np.ones(4), size=len(val_y)), val_y),
            _Rows(rng.dirichlet(np.ones(4), size=len(test_y)), test_y),
        )
        for seed in (42, 43, 44)
    }
    halves = stratified_halves(val_y, 2)
    report = repeated_coverage(samples, method, 0.25, halves)
    assert report == repeated_coverage(samples, method, 0.25, halves)
    assert report["n_splits"] == len(report["per_split"]) == 20
    for i, (fit, check) in enumerate(halves):
        split = report["per_split"][i]
        assert split["index"] == i
        for row in split["per_seed"]:
            val, test = samples[row["seed"]]
            threshold = calibrate(val.probabilities[fit], val_y[fit], method, 0.25)
            assert row["threshold"] == threshold
            for key, p, y in (
                ("val_check", val.probabilities[check], val_y[check]),
                ("test", test.probabilities, test_y),
            ):
                assert row[key] == metrics(p, y, method, threshold)["coverage"]

    for key in ("val_check", "test"):
        rows = report["per_split"]
        coverage = np.array([[r[key] for r in split["per_seed"]] for split in rows])
        assert coverage.shape == (20, 3)
        np.testing.assert_allclose([s[key] for s in rows], coverage.mean(axis=1))
        np.testing.assert_allclose(
            [s[key + "_seed_std"] for s in rows], coverage.std(axis=1, ddof=1)
        )
        assert report[key + "_mean"] == pytest.approx(coverage.mean())
        assert report[key + "_split_std"] == pytest.approx(coverage.mean(axis=1).std(ddof=1))
        assert report[key + "_seed_std"] == pytest.approx(coverage.mean(axis=0).std(ddof=1))


def test_one_run_ties_and_no_test_leakage() -> None:
    labels = np.zeros(20, dtype=np.int64)
    val = _Rows(np.full((20, 4), 0.25), labels)
    test = _Rows(np.tile([0.1, 0.7, 0.1, 0.1], (20, 1)), labels)
    plan = stratified_halves(labels, 32)
    result = repeated_coverage({42: (val, test)}, "lac", 0.1, plan)
    assert result["val_check_mean"] == 1 and result["test_mean"] == 0
    assert result["test_split_std"] == 0
    assert result["test_seed_std"] is None and result["val_check_seed_std"] is None
    for split in result["per_split"]:
        assert split["per_seed"][0]["threshold"] == 0.75
        assert split["test_seed_std"] is None


def test_reject_bad_partitions_and_labels() -> None:
    with pytest.raises(ValueError, match="two validation rows"):
        stratified_halves(np.array([0, 1, 1]), 0)
    with pytest.raises(ValueError, match="32-bit"):
        stratified_halves(np.array([0, 0]), 2**32 - 1)
    rows = _Rows(np.full((4, 4), 0.25), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="overlap"):
        repeated_coverage({42: (rows, rows)}, "lac", 0.1, [(np.array([0, 1]), np.array([1, 2]))])
    other = _Rows(rows.probabilities, rows.labels[::-1])
    with pytest.raises(ValueError, match="label order"):
        repeated_coverage(
            {42: (rows, rows), 43: (other, rows)}, "aps", 0.1, stratified_halves(rows.labels, 0)
        )
