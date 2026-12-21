"""Recompute diagnostics and comparisons from saved, aligned model outputs."""

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy.special import softmax
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluation.artifacts import model_card, plot_diagnostics, write_errors
from src.evaluation.metrics import (
    LABELS,
    Floats,
    Ints,
    K,
    comparisons,
    fit_temperature,
    nll,
    reliability,
)
from src.evaluation.pareto import profile_of, timing_metadata, write_results
from src.models.classical import make_baseline
from src.utils.config import LLM_VARIANTS, RESULT_MODELS, digest, read_json, save_json

LOG = logging.getLogger(__name__)
Outputs = dict[str, Floats | Ints]
LLM_COUNTS = ("shots", "input_tokens", "output_tokens", "cache_hits")


def baseline_folds(
    train: pd.DataFrame, folds: int, seed: int, c: float
) -> Iterator[tuple[Ints, Ints, Pipeline]]:
    """Share training-only splits and fold-local TF-IDF fits between CV and the audit."""
    y = train["label"].to_numpy(dtype=np.int64)
    if folds < 2 or np.bincount(y, minlength=K).min() < folds:
        raise ValueError("Use at least two folds and at most the smallest training class size")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit, holdout in splitter.split(train, y):
        pipeline = make_baseline(seed, c)
        pipeline.fit(train.iloc[fit]["text"], y[fit])
        yield fit, holdout, pipeline


def cross_validate(train: pd.DataFrame, folds: int, seed: int, c: float) -> pd.DataFrame:
    """Refit the entire reference pipeline in every fold to avoid vocabulary leakage."""
    y = train["label"].to_numpy(dtype=np.int64)
    scores = []
    for fold, (fit, holdout, pipeline) in enumerate(baseline_folds(train, folds, seed, c), start=1):
        predicted = pipeline.predict(train.iloc[holdout]["text"])
        scores.append(
            {
                "fold": fold,
                "n_train": len(fit),
                "n_eval": len(holdout),
                "accuracy": float(np.mean(y[holdout] == predicted)),
                "macro_f1": f1_score(y[holdout], predicted, average="macro", zero_division=0),
            }
        )
        LOG.info("Baseline CV fold %d/%d macro F1 %.4f", fold, folds, scores[-1]["macro_f1"])
    return pd.DataFrame(scores)


def _load(
    folder: Path, splits: dict[str, pd.DataFrame], cfg: DictConfig
) -> tuple[Outputs, dict[str, str | float | None]]:
    """Fail closed on partial output, non-finite scores or mismatched split labels."""
    stats = read_json(folder / "stats.json")
    if "dataset" in stats:
        manifest = Path(cfg.data.root) / "processed" / "manifest.json"
        if not manifest.is_file() or stats["dataset"] != digest(manifest):
            raise ValueError(f"{folder.name} was trained on a different dataset manifest")
    hard = folder.name in LLM_VARIANTS
    outputs: Outputs = {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
        for name in ("val", "test"):
            expected = splits[name]["label"].to_numpy()
            if not np.array_equal(archive[f"{name}_labels"], expected):
                raise ValueError(f"{folder.name} predictions do not match {name} label order")
            if hard:
                answers = archive[f"{name}_predictions"]
                if (
                    answers.shape != expected.shape
                    or answers.dtype.kind not in "iu"
                    or (answers < 0).any()
                    or (answers > K).any()
                ):
                    raise ValueError(f"Invalid {name} predictions for {folder.name}")
                outputs[name] = answers.astype(np.int64, copy=False)
            else:
                values = np.asarray(archive[f"{name}_logits"], dtype=np.float64)
                if values.shape != (len(expected), K) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {name} logits for {folder.name}")
                outputs[name] = values
    fields = ["params", "trainable_params", "train_seconds", "latency_ms"]
    if hard:
        fields.extend((*LLM_COUNTS, "cost_usd"))
    for key in fields:
        value = stats.get(key)
        if hard and key in ("params", "latency_ms") and key in stats and value is None:
            continue
        if (
            value is None
            or type(value) not in (int, float)
            or (key in LLM_COUNTS and type(value) is not int)
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Invalid performance statistics in {folder}")
    if hard:
        if stats["backend"] not in ("mock", "api", "local"):
            raise ValueError(f"Invalid LLM backend in {folder}")
        fields.extend(("backend", "model_id", "revision"))
    selected = {key: stats[key] for key in fields}
    selected.update(timing_metadata(folder, stats, profile_of(cfg)))
    return outputs, selected


def publish_results(root: Path, results: pd.DataFrame, profile: str) -> None:
    """Keep unavailable models in public tables, outside model selection and statistics."""
    values = results.astype(object).where(results.notna(), "").astype(str)
    if "backend" in values:
        # Keep the mock's usage and parsing diagnostics, never publish simulated scores.
        metrics = [
            "val_macro_f1",
            "macro_f1",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "weighted_f1",
            "mcc",
            "val_macro_f1_mean",
            "val_macro_f1_std",
            "macro_f1_mean",
            "macro_f1_std",
            "delta_vs_baseline",
            "ci_low",
            "ci_high",
        ]
        values.loc[values.backend == "mock", values.columns.intersection(metrics)] = ""
    write_results(root / "results.csv", values.to_dict(orient="records"), profile)


def _calibrate(
    folder: Path, val: Floats, raw: Floats, y_val: Ints, y: Ints
) -> tuple[dict[str, float], Floats, pd.DataFrame]:
    """Fit the temperature on validation only, for models that provide logits."""
    temp = fit_temperature(val, y_val)
    save_json(folder / "calibration.json", {"temperature": temp, "fitted_on": "val"})
    scaled = raw / temp
    probabilities = softmax(scaled, axis=1)
    raw_bins, raw_ece = reliability(softmax(raw, axis=1), y)
    calibrated_bins, ece = reliability(probabilities, y)
    bins = pd.concat(
        [raw_bins.assign(stage="Raw"), calibrated_bins.assign(stage="Calibrated")],
        ignore_index=True,
    )
    bins.to_csv(folder / "reliability.csv", index=False)
    measures = {
        "roc_auc_ovr": roc_auc_score(y, probabilities, average="macro", multi_class="ovr"),
        "raw_nll": nll(raw, y),
        "nll": nll(scaled, y),
        "raw_ece": raw_ece,
        "ece": ece,
        "brier": float(np.square(probabilities - np.eye(K)[y]).sum(axis=1).mean()),
        "temperature": temp,
    }
    return measures, probabilities.max(axis=1), bins


def _score(
    folder: Path, splits: dict[str, pd.DataFrame], outputs: Outputs
) -> tuple[dict[str, float], Ints]:
    """Score all rows. An unparseable response counts as an incorrect prediction."""
    y_val = splits["val"]["label"].to_numpy(dtype=np.int64)
    y = splits["test"]["label"].to_numpy(dtype=np.int64)
    columns: tuple[str, ...]
    confidence: Floats
    if folder.name in LLM_VARIANTS:
        val = np.asarray(outputs["val"], dtype=np.int64)
        predicted = np.asarray(outputs["test"], dtype=np.int64)
        measures = dict.fromkeys(
            ("roc_auc_ovr", "raw_nll", "nll", "raw_ece", "ece", "brier", "temperature"), np.nan
        )
        measures.update(
            val_unparseable=int((val == K).sum()), test_unparseable=int((predicted == K).sum())
        )
        confidence = np.full(len(y), np.nan)
        bins = None
        columns = (*LABELS, "Unparseable")
    else:
        val_logits = np.asarray(outputs["val"], dtype=np.float64)
        raw = np.asarray(outputs["test"], dtype=np.float64)
        val = val_logits.argmax(axis=1)
        predicted = raw.argmax(axis=1)
        measures, confidence, bins = _calibrate(folder, val_logits, raw, y_val, y)
        columns = LABELS
    matrix = confusion_matrix(y, predicted, labels=np.arange(len(columns)))[:K]
    pd.DataFrame(matrix, index=LABELS, columns=columns).to_csv(
        folder / "confusion.csv", index_label="true"
    )
    plot_diagnostics(folder / "diagnostics.png", matrix, bins)
    write_errors(folder, splits["test"], predicted, confidence)
    report = classification_report(
        y, predicted, labels=np.arange(K), target_names=LABELS, output_dict=True, zero_division=0
    )
    pd.DataFrame({key: report[key] for key in LABELS}).T.to_csv(
        folder / "classes.csv", index_label="topic"
    )
    macro = report["macro avg"]
    metrics = {
        "val_macro_f1": f1_score(y_val, val, labels=np.arange(K), average="macro", zero_division=0),
        "accuracy": float(np.mean(predicted == y)),
        "macro_f1": macro["f1-score"],
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "mcc": matthews_corrcoef(y, predicted),
        **measures,
    }
    return metrics, predicted


def evaluate(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evaluate available models and publish one comparison table and model card."""
    root = Path(cfg.output)
    paths = [root / "models" / name for name in RESULT_MODELS]
    available = [folder for folder in paths if (folder / "predictions.npz").is_file()]
    if not available:
        raise FileNotFoundError(f"No model predictions in {root / 'models'}. Run training first.")
    for key in ("train", "val", "test"):
        if set(splits[key]["label"]) != set(range(K)):
            raise ValueError(f"Expected all {K} AG News classes in {key}")
    data = {folder: _load(folder, splits, cfg) for folder in available}
    scores = []
    predictions = {}
    for folder, (outputs, stats) in data.items():
        metrics, predicted = _score(folder, splits, outputs)
        scores.append({"model": folder.name, **metrics, **stats})
        if stats.get("backend") != "mock":
            predictions[folder.name] = predicted
        LOG.info("Test %s macro F1 %.4f", folder.name, metrics["macro_f1"])
    results = pd.DataFrame(scores)
    # Preserve integer counts and leave unavailable fields blank in mixed-model CSVs.
    if "backend" in results:
        for field in ("params", "val_unparseable", "test_unparseable", *LLM_COUNTS):
            results[field] = results[field].astype("Int64")
    seed = int(cfg.seed)
    draws = int(cfg.eval.bootstrap)
    pairs = comparisons(splits["test"]["label"].to_numpy(dtype=np.int64), predictions, draws, seed)
    c = float(OmegaConf.select(cfg, "baseline.c", default=4.0))
    cv = cross_validate(splits["train"], int(cfg.eval.folds), seed, c)
    cv.to_csv(root / "baseline_cv.csv", index=False)
    pairs.to_csv(root / "comparisons.csv", index=False)
    publish_results(root, results, profile_of(cfg))
    model_card(cfg, results, splits, cv)
    return results
