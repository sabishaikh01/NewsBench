"""Sensitivity of validation-only conformal thresholds to stratified half splits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np
from sklearn.model_selection import train_test_split

from src.evaluation.conformal import Method, _check_labels, quantile, scores
from src.evaluation.metrics import Floats, Ints


class _Sample(Protocol):
    """Read only the arrays needed to measure coverage."""

    @property
    def probabilities(self) -> Floats: ...

    @property
    def labels(self) -> Ints: ...


def stratified_halves(labels: Ints, seed: int, repeats: int = 20) -> list[tuple[Ints, Ints]]:
    """Build one shared validation plan, with seed + i for zero-based split i."""
    _check_labels(labels, labels.size)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(seed) is not int or seed < 0 or seed + repeats > 2**32:
        raise ValueError("All validation split seeds must be unsigned 32-bit integers")
    if not labels.size or np.any(np.unique(labels, return_counts=True)[1] < 2):
        raise ValueError("Stratification requires at least two validation rows per present class")
    indices = np.arange(len(labels), dtype=np.int64)
    result = []
    for i in range(repeats):
        fit, check = train_test_split(
            indices, test_size=0.5, stratify=labels, random_state=seed + i
        )
        result.append((fit, check))
    return result


def _true_scores(sample: _Sample, method: Method) -> Floats:
    candidates = scores(sample.probabilities, method)
    _check_labels(sample.labels, len(candidates))
    return candidates[np.arange(len(candidates)), sample.labels]


def _sd(values: Floats) -> float | None:
    return float(values.std(ddof=1)) if len(values) > 1 else None


def repeated_coverage(
    samples: Mapping[int, tuple[_Sample, _Sample]],
    method: Method,
    alpha: float,
    halves: Sequence[tuple[Ints, Ints]],
) -> dict[str, Any]:
    """Average across training seeds within each split, then measure split variation.

    The training-seed SD uses each seed's mean across the same splits.
    The test sample is scored at each validation threshold, never used to set it.
    """
    if not samples or not halves:
        raise ValueError("Expected at least one training seed and one validation split")
    val, test = next(iter(samples.values()))
    n = len(val.labels)
    cached: dict[int, tuple[Floats, Floats]] = {}
    for seed, (v, t) in sorted(samples.items()):
        if not np.array_equal(v.labels, val.labels) or not np.array_equal(t.labels, test.labels):
            raise ValueError("Repeated coverage requires matching label order across seeds")
        cached[seed] = _true_scores(v, method), _true_scores(t, method)

    # Each column is one fixed fitted model. No re-ranking across half splits.
    held_out = np.empty((len(halves), len(cached)), dtype=np.float64)
    test_rates = np.empty_like(held_out)
    views = {"val_check": held_out, "test": test_rates}
    per_split = []
    for i, (fit, check) in enumerate(halves):
        if (
            fit.shape != (n // 2,)
            or check.shape != (n - n // 2,)
            or fit.dtype.kind not in "iu"
            or check.dtype.kind not in "iu"
            or not np.array_equal(np.sort(np.concatenate((fit, check))), np.arange(n))
        ):
            raise ValueError("Validation halves must partition all rows without overlap")
        per_seed = []
        for j, (seed, (v_scores, t_scores)) in enumerate(cached.items()):
            threshold = quantile(v_scores[fit], alpha)
            held_out[i, j] = (v_scores[check] <= threshold).mean()
            test_rates[i, j] = (t_scores <= threshold).mean()
            per_seed.append(
                {
                    "seed": seed,
                    "threshold": threshold,
                    "val_check": float(held_out[i, j]),
                    "test": float(test_rates[i, j]),
                }
            )
        row: dict[str, Any] = {"index": i, "per_seed": per_seed}
        for name, values in views.items():
            row[name] = float(values[i].mean())
            row[f"{name}_seed_std"] = _sd(values[i])
        per_split.append(row)

    result: dict[str, Any] = {"n_splits": len(halves), "per_split": per_split}
    for name, values in views.items():
        split_means = values.mean(axis=1)
        result[f"{name}_mean"] = float(split_means.mean())
        result[f"{name}_split_std"] = _sd(split_means)
        result[f"{name}_seed_std"] = _sd(values.mean(axis=0))
    return result
