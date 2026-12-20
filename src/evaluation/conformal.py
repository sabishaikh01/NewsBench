"""Deterministic split-conformal sets and review decisions for four-class probabilities."""

from __future__ import annotations

from decimal import Decimal
from math import ceil
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.evaluation.metrics import LABELS, Floats, Ints, K

Method = Literal["lac", "aps"]
METHODS: tuple[Method, ...] = ("lac", "aps")
Mask = NDArray[np.bool_]


def scores(probabilities: Floats, method: Method) -> Floats:
    """Score each candidate. APS includes its mass, breaking ties by class index."""
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim != 2
        or p.shape[1] != K
        or not len(p)
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError(f"Expected nonempty, normalized probabilities with {K} columns")
    if method == "lac":
        return 1.0 - p
    if method != "aps":
        raise ValueError("Expected lac or aps")
    order = np.argsort(-p, axis=1, kind="stable")
    mass = np.take_along_axis(p, order, axis=1).cumsum(axis=1)
    # Prevent floating-point accumulation from splitting ties at unit mass.
    mass[:, -1] = 1.0
    result = np.empty_like(p)
    np.put_along_axis(result, order, np.minimum(mass, 1.0), axis=1)
    return result


def quantile(values: Floats, alpha: float) -> float:
    """Return the exact k-th order statistic, with the bounded upper endpoint at k=n+1."""
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    if (
        values.ndim != 1
        or not values.size
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
    ):
        raise ValueError("Expected a nonempty vector of finite scores in [0, 1]")
    # Decimal avoids selecting the next rank at an integer boundary such as 100 * 0.07.
    k = ceil((len(values) + 1) * (1 - Decimal(str(alpha))))
    if k > len(values):
        return 1.0
    return float(np.partition(values, k - 1)[k - 1])


def _check_labels(labels: Ints, n: int) -> None:
    if (
        labels.shape != (n,)
        or labels.dtype.kind not in "iu"
        or np.any((labels < 0) | (labels >= K))
    ):
        raise ValueError("Expected one valid integer class label per article")


def calibrate(probabilities: Floats, labels: Ints, method: Method, alpha: float) -> float:
    """Use only the true-label scores of the supplied calibration rows."""
    candidates = scores(probabilities, method)
    _check_labels(labels, len(candidates))
    return quantile(candidates[np.arange(len(labels)), labels], alpha)


def predict_sets(
    probabilities: Floats, method: Method, threshold: float, max_set_size: int = 1
) -> tuple[Mask, Mask]:
    """Return a class membership matrix and a per-row needs-review flag."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if type(max_set_size) is not int or not 1 <= max_set_size <= K:
        raise ValueError(f"max_set_size must be an integer from 1 to {K}")
    included = scores(probabilities, method) <= threshold
    sizes = included.sum(axis=1)
    return included, (sizes == 0) | (sizes > max_set_size)


def metrics(
    probabilities: Floats,
    labels: Ints,
    method: Method,
    threshold: float,
    max_set_size: int = 1,
) -> dict[str, float | None]:
    """Measure coverage on all rows and top-1 accuracy on accepted articles only."""
    included, review = predict_sets(probabilities, method, threshold, max_set_size)
    _check_labels(labels, len(included))
    sizes = included.sum(axis=1)
    covered = included[np.arange(len(labels)), labels]
    correct = probabilities.argmax(axis=1) == labels
    result: dict[str, float | None] = {
        "coverage": float(covered.mean()),
        "mean_set_size": float(sizes.mean()),
        "empty_rate": float((sizes == 0).mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "multi_rate": float((sizes > 1).mean()),
        "review_rate": float(review.mean()),
        "accepted_accuracy": float(correct[~review].mean()) if (~review).any() else None,
    }
    for index, label in enumerate(LABELS):
        mask = labels == index
        key = "coverage_" + label.lower().replace("/", "_")
        result[key] = float(covered[mask].mean()) if mask.any() else None
    return result


def validation_halves(n: int, seed: int) -> tuple[Ints, Ints]:
    """Split by row index independently of labels, predictions and training seed."""
    if n < 2:
        raise ValueError("A validation split requires at least two articles")
    order = np.random.default_rng(seed).permutation(n).astype(np.int64)
    return order[: n // 2], order[n // 2 :]
