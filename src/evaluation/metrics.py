"""Multiclass calibration and paired inference on a common test split."""

from collections.abc import Mapping
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import binomtest

LABELS = ("World", "Sports", "Business", "Sci/Tech")
K = len(LABELS)
Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def nll(logits: Floats, labels: Ints) -> float:
    """Compute mean negative log likelihood without converting to probabilities."""
    correct = logits[np.arange(len(labels)), labels]
    return float(np.mean(logsumexp(logits, axis=1) - correct))


def fit_temperature(val_logits: Floats, val_labels: Ints) -> float:
    """Fit one positive scale by minimizing validation NLL, keeping class rankings."""
    result = minimize_scalar(
        lambda log_t: nll(val_logits / np.exp(log_t), val_labels),
        method="bounded",
        bounds=(np.log(0.05), np.log(20.0)),
    )
    if not result.success or result.fun >= nll(val_logits, val_labels):
        return 1.0
    return float(np.exp(result.x))


def reliability(probs: Floats, labels: Ints, bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Return occupied equal-width confidence bins and top-label ECE."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    frame = pd.DataFrame(
        {
            "bin": np.minimum((confidence * bins).astype(int), bins - 1),
            "confidence": confidence,
            "correct": correct,
        }
    )
    summary = frame.groupby("bin", as_index=False).agg(
        count=("correct", "size"),
        accuracy=("correct", "mean"),
        confidence=("confidence", "mean"),
    )
    gap = (summary["accuracy"] - summary["confidence"]).abs()
    return summary, float((gap * summary["count"]).sum() / len(labels))


def _macro_f1(confusions: Ints) -> Floats:
    """Count invalid answers as false negatives while averaging over the K real topics."""
    denom = confusions.sum(axis=1)[:, :K] + confusions.sum(axis=2)
    tp = confusions.diagonal(axis1=1, axis2=2)
    return np.asarray((2.0 * tp / np.maximum(denom, 1)).mean(axis=1), dtype=np.float64)


def paired_bootstrap(y: Ints, baseline: Ints, predictions: Ints, n: int, seed: int) -> Floats:
    """Return macro-F1 deltas vs baseline, observed first, then one row per paired draw.

    Each row of predictions is a run on the same ordered test set. Every draw uses
    one index vector across the reference and all runs, including different seeds.
    """
    if n <= 0:
        raise ValueError("eval.bootstrap must be positive")
    if (
        y.ndim != 1
        or not y.size
        or baseline.shape != y.shape
        or predictions.ndim != 2
        or predictions.shape[1] != y.size
        or not predictions.size
    ):
        raise ValueError("Paired bootstrap requires aligned nonempty test rows")
    outputs = np.vstack((baseline, predictions))
    if np.any((y < 0) | (y >= K)) or np.any((outputs < 0) | (outputs > K)):
        raise ValueError("Invalid class in paired bootstrap")

    # Column K holds unparseable responses. Encode one confusion cell per article.
    width = K + 1
    cells = y * width + outputs
    scores = np.empty((n + 1, len(outputs)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for start in range(0, n + 1, 64):
        # Bound working memory independently of the number of draws and models.
        count = min(64, n + 1 - start)
        indices = rng.integers(len(y), size=(count - int(start == 0), len(y)))
        if start == 0:
            indices = np.vstack((np.arange(len(y)), indices))
        offsets = np.arange(count)[:, None] * K * width
        for col, run in enumerate(cells):
            counts = np.bincount((run[indices] + offsets).ravel(), minlength=count * K * width)
            scores[start : start + count, col] = _macro_f1(counts.reshape(count, K, width))
    return scores[:, 1:] - scores[:, :1]


def _paired_interval(
    y: Ints, a: Ints, b: Ints, n: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Bootstrap test rows jointly via counts of (truth, A, B) instead of n x rows indices."""
    # K is a possible prediction for an unparseable answer, never a true label.
    width = K + int((a == K).any() or (b == K).any())
    counts = np.bincount(y * width**2 + a * width + b, minlength=K * width**2)
    samples = rng.multinomial(len(y), counts / len(y), size=n)
    # The first matrix is the original sample. Others are paired bootstrap draws.
    joint = np.vstack((counts, samples)).reshape(n + 1, K, width, width)
    deltas = _macro_f1(joint.sum(axis=3)) - _macro_f1(joint.sum(axis=2))
    low, high = np.quantile(deltas[1:], [0.025, 0.975])
    return float(deltas[0]), float(low), float(high)


def comparisons(y: Ints, predictions: Mapping[str, Ints], n: int, seed: int) -> pd.DataFrame:
    """Pairwise macro-F1 intervals and exact McNemar tests with Holm adjustment."""
    if n <= 0:
        raise ValueError("eval.bootstrap must be positive")
    rng = np.random.default_rng(seed)
    rows = []
    for (name_a, a), (name_b, b) in combinations(predictions.items(), 2):
        if a.shape != y.shape or b.shape != y.shape:
            raise ValueError("Paired comparisons require matching test rows")
        a_only = int(np.sum((a == y) & (b != y)))
        b_only = int(np.sum((a != y) & (b == y)))
        discordant = a_only + b_only
        p = float(binomtest(a_only, discordant).pvalue) if discordant else 1.0
        delta, low, high = _paired_interval(y, a, b, n, rng)
        rows.append((name_a, name_b, delta, low, high, a_only, b_only, p))
    frame = pd.DataFrame(
        rows,
        columns=[
            "model_a",
            "model_b",
            "macro_f1_delta",
            "ci_low",
            "ci_high",
            "a_only_correct",
            "b_only_correct",
            "mcnemar_p",
        ],
    )
    # Holm's step-down procedure controls family-wise error across all pairs.
    values = frame["mcnemar_p"].to_numpy(dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.maximum.accumulate(values[order] * np.arange(len(rows), 0, -1))
    frame["holm_p"] = np.minimum(adjusted, 1)
    return frame
