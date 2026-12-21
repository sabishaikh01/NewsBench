"""Per-article OOD scores and validation-only operating points. Higher means more unusual."""

from decimal import Decimal
from math import floor, isfinite

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import auc, roc_curve

from src.evaluation.metrics import Floats, Ints, K


def _check_scores(values: Floats) -> None:
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty vector of finite OOD scores")


def _check_matrix(values: Floats) -> None:
    if values.ndim != 2 or values.shape[1] != K or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Expected a nonempty, finite matrix with {K} columns")


def _check_probabilities(probabilities: Floats) -> None:
    _check_matrix(probabilities)
    if np.any((probabilities < 0) | (probabilities > 1)) or not np.allclose(
        probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-7
    ):
        raise ValueError("Expected normalized class probabilities")


def msp(probabilities: Floats) -> Floats:
    """Orient maximum softmax probability as an OOD score by taking 1 - max(p)."""
    _check_probabilities(probabilities)
    return np.asarray(1.0 - probabilities.max(axis=1), dtype=np.float64)


def energy(logits: Floats, temperature: float) -> Floats:
    """Compute -T log(sum(exp(logits/T))) using the saved validation temperature T."""
    _check_matrix(logits)
    if type(temperature) not in (int, float) or not isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected a finite positive temperature")
    raw = np.asarray(logits, dtype=np.float64)
    return np.asarray(-temperature * logsumexp(raw / temperature, axis=1), dtype=np.float64)


def threshold(validation: Floats, fpr: float = 0.05) -> float:
    """Flag scores strictly above rank n - floor(n * fpr). Ties reduce the achieved FPR."""
    _check_scores(validation)
    if type(fpr) not in (int, float) or not 0 < fpr < 1:
        raise ValueError("Validation FPR must be strictly between 0 and 1")
    # With binary floats even 100 * 0.29 can round below an integer.
    allowed = floor(len(validation) * Decimal(str(fpr)))
    index = len(validation) - allowed - 1
    return float(np.partition(validation, index)[index])


def detection(clean: Floats, shifted: Floats) -> dict[str, float]:
    """Shifted is positive. FPR95 uses the first empirical ROC point at or above 95% TPR."""
    _check_scores(clean)
    _check_scores(shifted)
    labels = np.concatenate((np.zeros(len(clean)), np.ones(len(shifted))))
    values = np.concatenate((clean, shifted))
    fpr, tpr, _ = roc_curve(labels, values, drop_intermediate=False)
    return {"auroc": float(auc(fpr, tpr)), "fpr95": float(fpr[np.searchsorted(tpr, 0.95)])}


def flag_metrics(
    scores: Floats, cutoff: float, probabilities: Floats, labels: Ints
) -> dict[str, float | None]:
    """Return the share flagged and the fraction of all top-1 errors that were flagged."""
    _check_scores(scores)
    _check_probabilities(probabilities)
    if not isfinite(cutoff):
        raise ValueError("Expected a finite validation cutoff")
    if (
        len(probabilities) != len(scores)
        or labels.shape != scores.shape
        or labels.dtype.kind not in "iu"
        or np.any((labels < 0) | (labels >= K))
    ):
        raise ValueError("Expected one score, prediction and integer class label per article")
    flagged = scores > cutoff
    errors = probabilities.argmax(axis=1) != labels
    return {
        "flagged_rate": float(flagged.mean()),
        "error_recall": float(flagged[errors].mean()) if errors.any() else None,
    }
