"""Score aligned test perturbations and independent external news cohorts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.evaluation.metrics import LABELS, Floats, Ints, K, _macro_f1, paired_bootstrap


@dataclass(frozen=True)
class Predictions:
    """One model seed and slice. Balanced indices refer to this slice's own rows."""

    truth: Ints
    predicted: Ints
    balanced: Ints | None = None


def _matrix(truth: Ints, predicted: Ints) -> Ints:
    """Retain unparseable answers in column K as false negatives."""
    if (
        truth.ndim != 1
        or not truth.size
        or predicted.shape != truth.shape
        or truth.dtype.kind not in "iu"
        or predicted.dtype.kind not in "iu"
        or np.any((truth < 0) | (truth >= K))
        or np.any((predicted < 0) | (predicted > K))
    ):
        raise ValueError("Expected aligned, nonempty integer labels and predictions")
    cells = truth * (K + 1) + predicted
    return np.bincount(cells, minlength=K * (K + 1)).reshape(K, K + 1)


def macro_f1(truth: Ints, predicted: Ints) -> float:
    """Use all four real labels for both the clean-score guard and slice scores."""
    return float(_macro_f1(_matrix(truth, predicted)[None])[0])


def _check_balance(batch: Predictions) -> None:
    indices = batch.balanced
    if (
        indices is None
        or indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or np.any((indices < 0) | (indices >= batch.truth.size))
        or np.unique(indices).size != indices.size
        or np.ptp(np.bincount(batch.truth[indices], minlength=K)) != 0
    ):
        raise ValueError("Expected a class-balanced HuffPost subsample without replacement")


def _corpus_draws(batches: list[Predictions], draws: int, rng: np.random.Generator) -> Floats:
    """Bootstrap one corpus, sharing the same sampled articles across all seeds.

    Rows with identical truth and prediction vectors are interchangeable. Drawing
    their joint frequencies is exactly a row bootstrap, with far fewer columns
    than the number of articles. Never pool confusion matrices before scoring.
    """
    rows = np.column_stack([batches[0].truth, *(b.predicted for b in batches)])
    patterns, counts = np.unique(rows, axis=0, return_counts=True)
    width = K + 1
    cells = patterns[:, :1] * width + patterns[:, 1:]
    basis = np.eye(K * width, dtype=np.int64)
    scores = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 128):
        size = min(128, draws - start)
        frequencies = rng.multinomial(len(rows), counts / len(rows), size=size)
        values = [_macro_f1((frequencies @ basis[col]).reshape(size, K, width)) for col in cells.T]
        scores[start : start + size] = np.mean(values, axis=0)
    return scores


def _scores(batch: Predictions, clean: float, seed: int, *, external: bool) -> dict[str, Any]:
    matrix = _matrix(batch.truth, batch.predicted)
    score = float(_macro_f1(matrix[None])[0])
    result: dict[str, Any] = {
        "seed": seed,
        "macro_f1": score,
        "accuracy": float(np.mean(batch.truth == batch.predicted)),
        "drop": clean - score,
        "unparseable": int(matrix[:, K].sum()),
    }
    if external:
        _check_balance(batch)
        subset = batch.balanced
        assert subset is not None
        denom = matrix.sum(axis=1) + matrix[:, :K].sum(axis=0)
        f1 = 2.0 * matrix.diagonal() / np.maximum(denom, 1)
        result.update(
            balanced_macro_f1=macro_f1(batch.truth[subset], batch.predicted[subset]),
            per_class_f1=dict(zip(LABELS, f1.tolist(), strict=True)),
            confusion_matrix=matrix.tolist(),
        )
    return result


def _summary(
    name: str, batches: list[Predictions], clean: list[float], seeds: list[int]
) -> dict[str, Any]:
    external = name.startswith("huffpost_")
    first = batches[0]
    for batch in batches:
        matching_subset = batch.balanced is first.balanced or (
            batch.balanced is not None
            and first.balanced is not None
            and np.array_equal(batch.balanced, first.balanced)
        )
        if not matching_subset or not np.array_equal(batch.truth, first.truth):
            raise ValueError(f"{name} has inconsistent rows across seeds")
    details = [
        _scores(batch, reference, seed, external=external)
        for batch, reference, seed in zip(batches, clean, seeds, strict=True)
    ]
    multiple = len(seeds) > 1
    row: dict[str, Any] = {
        "slice": name,
        "n": len(first.truth),
        "seeds": seeds,
        "n_runs": len(seeds),
        "aggregation": "mean ± std" if multiple else "single",
        "per_seed": details,
        "ci_low": None,
        "ci_high": None,
        "ci_method": None,
        "balanced_n": None,
        "balanced_macro_f1": None,
        "balanced_macro_f1_std": None,
        "per_class_f1": None,
        "confusion_matrix": None,
    }
    fields = ["macro_f1", "accuracy", "drop"]
    if external:
        assert first.balanced is not None
        fields.append("balanced_macro_f1")
        width = K + int(any(d["unparseable"] for d in details))
        for d in details:
            d["confusion_matrix"] = [line[:width] for line in d["confusion_matrix"]]
        row.update(
            balanced_n=len(first.balanced),
            per_class_f1={
                label: float(np.mean([d["per_class_f1"][label] for d in details]))
                for label in LABELS
            },
            confusion_matrix=(
                np.mean([d["confusion_matrix"] for d in details], axis=0).tolist()
                if multiple
                else details[0]["confusion_matrix"]
            ),
            confusion_aggregation="mean counts across seeds" if multiple else "counts",
            confusion_columns=[*LABELS, "Unparseable"][:width],
        )
    for field in fields:
        values = [d[field] for d in details]
        row[field] = float(np.mean(values))
        row[f"{field}_std"] = float(np.std(values, ddof=1)) if multiple else None
    return row


def summarize(
    runs: dict[int, dict[str, Predictions]], *, draws: int, seed: int
) -> list[dict[str, Any]]:
    """Report clean minus slice F1, conditional on the available fitted models.

    Test perturbations are paired by row. HuffPost and AG News are independent
    samples. In both cases, average seed scores within a draw before taking
    percentiles. The separate sample standard deviations quantify seed variation.
    """
    if type(draws) is not int or draws <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("Expected a positive bootstrap count and nonnegative seed")
    seeds = sorted(runs)
    if not seeds or "clean" not in runs[seeds[0]]:
        raise ValueError("A clean test run is required")
    first = runs[seeds[0]]
    if any(run.keys() != first.keys() for run in runs.values()):
        raise ValueError("Every seed must cover the same set of slices")
    data = {name: [runs[s][name] for s in seeds] for name in first}
    clean = [macro_f1(b.truth, b.predicted) for b in data["clean"]]
    rows = {name: _summary(name, batches, clean, seeds) for name, batches in data.items()}
    paired = [name for name in first if name != "clean" and not name.startswith("huffpost_")]
    if paired:
        truth = first["clean"].truth
        if any(not np.array_equal(first[name].truth, truth) for name in paired):
            raise ValueError("Paired test slices must preserve the clean label order")
        drops = np.zeros((draws, len(paired)), dtype=np.float64)
        for s in seeds:
            shifted = np.stack([runs[s][name].predicted for name in paired])
            # Reusing the seed draws the same test indices across all training seeds.
            deltas = paired_bootstrap(truth, runs[s]["clean"].predicted, shifted, draws, seed)
            drops -= deltas[1:] / len(seeds)
        for name, (low, high) in zip(
            paired, np.quantile(drops, [0.025, 0.975], axis=0).T, strict=True
        ):
            rows[name].update(ci_method="paired", ci_low=float(low), ci_high=float(high))

    external = [name for name in first if name.startswith("huffpost_")]
    if external:
        ag, hp = np.random.SeedSequence(seed).spawn(2)
        reference = _corpus_draws(data["clean"], draws, np.random.default_rng(ag))
        for name in external:
            shifted_scores = _corpus_draws(data[name], draws, np.random.default_rng(hp))
            low, high = np.quantile(reference - shifted_scores, [0.025, 0.975])
            rows[name].update(ci_method="independent", ci_low=float(low), ci_high=float(high))
    return list(rows.values())
