"""Seeded two-sample tests on equal-sized batches of frozen sentence embeddings."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

Embeddings = NDArray[np.float32]
Matrix = NDArray[np.float64]


def _pool(reference: Embeddings, current: Embeddings, n_permutations: int, seed: int) -> Matrix:
    if type(n_permutations) is not int or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if (
        reference.ndim != 2
        or reference.shape != current.shape
        or len(reference) < 2
        or not reference.shape[1]
        or not np.isfinite(reference).all()
        or not np.isfinite(current).all()
    ):
        raise ValueError("Expected matching finite embedding matrices with at least two rows")
    return np.concatenate((reference, current), dtype=np.float64)


def _rbf(samples: Matrix) -> tuple[Matrix, float]:
    """Set sigma from all unordered off-diagonal distances, independent of group labels."""
    # Reuse one Gram matrix for squared distances and then for the RBF kernel.
    gram = samples @ samples.T
    norms = np.diag(gram).copy()
    gram *= -2
    gram += norms[:, None]
    gram += norms[None, :]
    np.maximum(gram, 0.0, out=gram)
    distances = squareform(gram, checks=False)
    np.sqrt(distances, out=distances)
    sigma = float(np.median(distances, overwrite_input=True))
    if sigma == 0.0:
        # A majority of duplicate pairs can make the median zero. A constant
        # sample has kernel one at every bandwidth, so use unit bandwidth there.
        positive = distances[distances > 0]
        sigma = float(np.median(positive, overwrite_input=True)) if positive.size else 1.0
    gram *= -0.5 / sigma**2
    np.exp(gram, out=gram)
    return gram, sigma


def mmd_test(
    reference: Embeddings, current: Embeddings, *, n_permutations: int = 500, seed: int = 42
) -> dict[str, float]:
    """Biased RBF MMD² including diagonals, with a one-sided permutation test."""
    samples = _pool(reference, current, n_permutations, seed)
    kernel, bandwidth = _rbf(samples)
    n = len(reference)
    # Each balanced sign vector s gives MMD² = s.T @ K @ s / n².
    signs = np.empty((n_permutations + 1, 2 * n), dtype=np.float64)
    signs[0, :n], signs[0, n:] = -1.0, 1.0
    rng = np.random.default_rng(seed)
    rng.permuted(np.broadcast_to(signs[0], signs[1:].shape), axis=1, out=signs[1:])
    scores = np.einsum("ij,ij->i", signs @ kernel, signs) / n**2
    observed = max(float(scores[0]), 0.0)
    # Count ties inclusively even if the order of floating-point additions differs.
    exceedances = int(np.count_nonzero(scores[1:] >= observed - 32 * np.finfo(float).eps))
    return {
        "mmd2": observed,
        "bandwidth": bandwidth,
        "mmd_p": (exceedances + 1) / (n_permutations + 1),
    }


def classifier_test(
    reference: Embeddings, current: Embeddings, *, n_permutations: int = 500, seed: int = 42
) -> dict[str, float]:
    """Two-fold domain AUROC and a Bonferroni test of held-out discrimination.

    Each fold's classifier is independent of that fold's held-out labels under
    the null. Only permute labels within that fold, since pooled out-of-fold
    scores depend on the other fold's labels. Bonferroni allows dependent folds.
    """
    samples = _pool(reference, current, n_permutations, seed)
    labels = np.repeat([0, 1], len(reference))
    folds = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    rng = np.random.default_rng([seed, 1])
    aucs, p_values = [], []
    for train, test in folds.split(samples, labels):
        model = LogisticRegression(max_iter=1000, random_state=seed)
        model.fit(samples[train], labels[train])
        scores = model.decision_function(samples[test])
        # AUROC is a monotone function of the positive rank sum for fixed
        # class counts. Average ranks give half credit for tied scores.
        ranks = rankdata(scores, method="average")
        y = labels[test].astype(np.float64)
        positives = int(y.sum())
        observed = float(y @ ranks)
        aucs.append(
            (observed - positives * (positives + 1) / 2) / (positives * (len(y) - positives))
        )
        shuffled = rng.permuted(np.broadcast_to(y, (n_permutations, len(y))), axis=1)
        exceedances = int(np.count_nonzero(shuffled @ ranks >= observed))
        p_values.append((exceedances + 1) / (n_permutations + 1))
    return {"cv_auc": float(np.mean(aucs)), "classifier_p": min(1.0, 2 * min(p_values))}
