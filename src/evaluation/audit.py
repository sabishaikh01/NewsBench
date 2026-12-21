"""Training label audit from two aligned matrices of out-of-fold probabilities."""

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import LABELS, Floats, Ints, K


def _check_inputs(labels: Ints, baseline: Floats, embed_lr: Floats) -> None:
    if (
        labels.ndim != 1
        or not labels.size
        or labels.dtype.kind not in "iu"
        or np.any((labels < 0) | (labels >= K))
    ):
        raise ValueError("Expected a nonempty vector of integer training labels in class order")
    for probabilities in (baseline, embed_lr):
        if (
            probabilities.shape != (len(labels), K)
            or probabilities.dtype.kind not in "fiu"
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-7)
        ):
            raise ValueError("Expected one normalized probability vector per training row")


def _calibrate_counts(raw: Ints, totals: Ints) -> Ints:
    """Restore each given class's observed count by largest remainder, ties in class order."""
    counts = np.zeros_like(raw)
    for i, row in enumerate(raw):
        assigned = row.sum()
        if not assigned:
            continue
        counts[i], remainders = np.divmod(row * totals[i], assigned)
        leftover = totals[i] - counts[i].sum()
        order = np.argsort(-remainders, kind="stable")
        counts[i, order[:leftover]] += 1
    return counts


def _confident_joint(labels: Ints, probabilities: Floats) -> dict[str, Any]:
    """Estimate given × inferred class counts independently of the review thresholds."""
    totals = np.bincount(labels, minlength=K)
    thresholds = np.full(K, np.inf)
    for k in np.flatnonzero(totals):
        own = probabilities[labels == k, k]
        # Guard against the mean of constant scores rounding above every observation.
        thresholds[k] = min(own.mean(), own.max())

    qualified = np.where(probabilities >= thresholds, probabilities, -np.inf)
    best = qualified.max(axis=1, keepdims=True)
    assigned = np.isfinite(best[:, 0]) & ((qualified == best).sum(axis=1) == 1)
    raw = np.zeros((K, K), dtype=np.int64)
    np.add.at(raw, (labels[assigned], qualified[assigned].argmax(axis=1)), 1)
    counts = _calibrate_counts(raw, totals)
    coverage = counts.sum(axis=1)
    errors = coverage - counts.diagonal()
    return {
        "raw_confident_joint": raw.tolist(),
        "confident_joint": counts.tolist(),
        "class_thresholds": {
            label: float(thresholds[k]) if totals[k] else None for k, label in enumerate(LABELS)
        },
        "noise_rate_by_class": {
            label: float(errors[k] / coverage[k]) if coverage[k] else None
            for k, label in enumerate(LABELS)
        },
        "noise_rate": float(errors.sum() / len(labels))
        if np.array_equal(coverage, totals)
        else None,
        "unassigned": int((~assigned).sum()),
    }


def audit_scores(
    labels: Ints,
    baseline: Floats,
    embed_lr: Floats,
    *,
    self_confidence: float = 0.20,
    agreement: float = 0.70,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank jointly flagged rows by one minus mean probability of the recorded label.

    Input row order defines the zero-based training IDs. Both models must have
    low self-confidence and a unique, high-confidence vote for the same alternative.
    """
    _check_inputs(labels, baseline, embed_lr)
    for cutoff in (self_confidence, agreement):
        if type(cutoff) not in (int, float) or not 0 <= cutoff <= 1:
            raise ValueError("Audit thresholds must be probabilities in [0, 1]")
    labels = labels.astype(np.int64, copy=False)
    a = baseline.astype(np.float64, copy=False)
    b = embed_lr.astype(np.float64, copy=False)
    rows = np.arange(len(labels))
    given_a, given_b = a[rows, labels], b[rows, labels]
    proposed = a.argmax(axis=1)
    alt_a, alt_b = a[rows, proposed], b[rows, proposed]
    flagged = (
        (given_a < self_confidence)
        & (given_b < self_confidence)
        & (proposed != labels)
        & (proposed == b.argmax(axis=1))
        & ((a == alt_a[:, None]).sum(axis=1) == 1)
        & ((b == alt_b[:, None]).sum(axis=1) == 1)
        & (alt_a >= agreement)
        & (alt_b >= agreement)
    )
    score = 1.0 - (given_a + given_b) / 2
    ids = np.flatnonzero(flagged)
    ids = ids[np.argsort(-score[ids], kind="stable")]
    names = np.asarray(LABELS)
    table = pd.DataFrame(
        {
            "train_id": ids,
            "given_label": names[labels[ids]],
            "suggested_label": names[proposed[ids]],
            "score": score[ids],
            "baseline_self_confidence": given_a[ids],
            "embed_lr_self_confidence": given_b[ids],
            "baseline_suggested_probability": alt_a[ids],
            "embed_lr_suggested_probability": alt_b[ids],
            "models_agree": "baseline+embed_lr",
        }
    )
    pairs = np.zeros((K, K), dtype=np.int64)
    np.add.at(pairs, (labels[ids], proposed[ids]), 1)
    return table, {
        "n": len(labels),
        "flagged": len(ids),
        "pair_counts": pairs.tolist(),
        **_confident_joint(labels, (a + b) / 2),
    }
