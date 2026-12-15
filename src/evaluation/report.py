"""Recompute diagnostics and comparisons from saved, aligned model outputs."""

import logging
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
from src.models.classical import make_baseline
from src.utils.config import MODELS, digest, read_json, save_json

LOG = logging.getLogger(__name__)


def cross_validate(train: pd.DataFrame, folds: int, seed: int, c: float) -> pd.DataFrame:
    """Refit the entire reference pipeline in every fold to avoid vocabulary leakage."""
    y = train["label"].to_numpy(dtype=np.int64)
    if folds < 2 or np.bincount(y, minlength=K).min() < folds:
        raise ValueError("Use at least two folds and at most the smallest training class size")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    for fold, (fit, holdout) in enumerate(splitter.split(train, y), start=1):
        pipeline = make_baseline(seed, c)
        pipeline.fit(train.iloc[fit]["text"], y[fit])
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
) -> tuple[dict[str, Floats], dict[str, float]]:
    """Fail closed on partial output, non-finite scores or mismatched split labels."""
    stats = read_json(folder / "stats.json")
    if "dataset" in stats:
        manifest = Path(cfg.data.root) / "processed" / "manifest.json"
        if not manifest.is_file() or stats["dataset"] != digest(manifest):
            raise ValueError(f"{folder.name} was trained on a different dataset manifest")
    logits: dict[str, Floats] = {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
        for name in ("val", "test"):
            expected = splits[name]["label"].to_numpy()
            if not np.array_equal(archive[f"{name}_labels"], expected):
                raise ValueError(f"{folder.name} predictions do not match {name} label order")
            values = np.asarray(archive[f"{name}_logits"], dtype=np.float64)
            if values.shape != (len(expected), K) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} logits for {folder.name}")
            logits[name] = values
    fields = ("params", "trainable_params", "train_seconds", "latency_ms")
    if any(key not in stats or not np.isfinite(stats[key]) or stats[key] < 0 for key in fields):
        raise ValueError(f"Invalid performance statistics in {folder}")
    return logits, {name: stats[name] for name in fields}


def _score(
    folder: Path, splits: dict[str, pd.DataFrame], logits: dict[str, Floats]
) -> tuple[dict[str, float], Ints]:
    """Scale on validation only. Use test labels exclusively for final diagnostics."""
    y_val = splits["val"]["label"].to_numpy(dtype=np.int64)
    y = splits["test"]["label"].to_numpy(dtype=np.int64)
    temp = fit_temperature(logits["val"], y_val)
    save_json(folder / "calibration.json", {"temperature": temp, "fitted_on": "val"})
    raw = logits["test"]
    scaled = raw / temp
    probabilities = softmax(scaled, axis=1)
    predicted = np.asarray(raw.argmax(axis=1), dtype=np.int64)
    raw_bins, raw_ece = reliability(softmax(raw, axis=1), y)
    calibrated_bins, ece = reliability(probabilities, y)
    bins = pd.concat(
        [raw_bins.assign(stage="Raw"), calibrated_bins.assign(stage="Calibrated")],
        ignore_index=True,
    )
    bins.to_csv(folder / "reliability.csv", index=False)
    matrix = confusion_matrix(y, predicted, labels=np.arange(K))
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        folder / "confusion.csv", index_label="true"
    )
    plot_diagnostics(folder / "diagnostics.png", matrix, bins)
    write_errors(folder, splits["test"], predicted, probabilities.max(axis=1))
    report = classification_report(
        y, predicted, labels=np.arange(K), target_names=LABELS, output_dict=True, zero_division=0
    )
    pd.DataFrame({key: report[key] for key in LABELS}).T.to_csv(
        folder / "classes.csv", index_label="topic"
    )
    macro = report["macro avg"]
    metrics = {
        "val_macro_f1": f1_score(y_val, logits["val"].argmax(1), average="macro", zero_division=0),
        "accuracy": report["accuracy"],
        "macro_f1": macro["f1-score"],
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "mcc": matthews_corrcoef(y, predicted),
        "roc_auc_ovr": roc_auc_score(y, probabilities, average="macro", multi_class="ovr"),
        "raw_nll": nll(raw, y),
        "nll": nll(scaled, y),
        "raw_ece": raw_ece,
        "ece": ece,
        "brier": float(np.square(probabilities - np.eye(K)[y]).sum(axis=1).mean()),
        "temperature": temp,
    }
    return metrics, predicted


def evaluate(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evaluate available models and publish one comparison table and model card."""
    root = Path(cfg.output)
    paths = [root / "models" / name for name in MODELS]
    available = [folder for folder in paths if (folder / "predictions.npz").is_file()]
    if not available:
        raise FileNotFoundError(f"No model predictions in {root / 'models'}. Run training first.")
    for key in ("train", "val", "test"):
        if set(splits[key]["label"]) != set(range(K)):
            raise ValueError(f"Expected all {K} AG News classes in {key}")
    data = {folder: _load(folder, splits, cfg) for folder in available}
    scores = []
    predictions = {}
    for folder, (logits, stats) in data.items():
        metrics, predicted = _score(folder, splits, logits)
        scores.append({"model": folder.name, **metrics, **stats})
        predictions[folder.name] = predicted
        LOG.info("Test %s macro F1 %.4f", folder.name, metrics["macro_f1"])
    results = pd.DataFrame(scores)
    seed = int(cfg.seed)
    draws = int(cfg.eval.bootstrap)
    pairs = comparisons(splits["test"]["label"].to_numpy(dtype=np.int64), predictions, draws, seed)
    c = float(OmegaConf.select(cfg, "baseline.c", default=4.0))
    cv = cross_validate(splits["train"], int(cfg.eval.folds), seed, c)
    cv.to_csv(root / "baseline_cv.csv", index=False)
    pairs.to_csv(root / "comparisons.csv", index=False)
    results.to_csv(root / "results.csv", index=False)
    model_card(cfg, results, splits, cv)
    return results
