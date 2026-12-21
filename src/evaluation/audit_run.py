"""Training-only out-of-fold audit and an isolated TF-IDF removal diagnostic."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from src.data import pipeline
from src.data.external import evaluation_output
from src.evaluation.audit import audit_scores
from src.evaluation.drift_run import _encode
from src.evaluation.metrics import LABELS, Floats, Ints, K
from src.evaluation.report import baseline_folds
from src.evaluation.robustness_metrics import macro_f1
from src.models.assets import MINILM_REVISION, REVISIONS
from src.models.classical import make_baseline
from src.training.records import view_sha256
from src.utils.config import digest, read_json, save_json

LOG = logging.getLogger(__name__)
FOLDS = 5
REVIEW_SIZE = 40
Record = dict[str, Any]


def _output(cfg: DictConfig, smoke: bool) -> Path:
    """Confine the private review to a new child of the Git-ignored runs directory."""
    profile = "smoke" if smoke else "full"
    path = (
        Path(cfg.output)
        if cfg.output
        else Path("runs") / f"audit-{profile}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    target = path.resolve()
    runs = Path("runs").resolve()
    if (
        target.parent != runs
        or target.name.casefold() in {"full", "smoke"}
        or target.is_relative_to(Path(cfg.data.root).resolve())
    ):
        raise ValueError(
            "Audit output must be a new direct subdirectory of runs, outside full and smoke"
        )
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {target}")
    return target


def _settings(cfg: DictConfig) -> str:
    opts = cfg.robustness.audit
    if type(opts.seed) is not int or not 0 <= opts.seed < 2**32:
        raise ValueError("audit.seed must be an unsigned 32-bit integer")
    for key in ("self_confidence", "agreement"):
        if type(opts[key]) not in (int, float) or not 0 <= opts[key] <= 1:
            raise ValueError(f"audit.{key} must be in [0,1]")
    device = str(opts.device)
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" or (device == "cuda" and torch.cuda.is_available()):
        return device
    raise ValueError("Expected auto, cpu or an available cuda device")


def out_of_fold(train: pd.DataFrame, cfg: DictConfig, device: str) -> tuple[Floats, Floats, Ints]:
    """Use identical folds for two independent views. No supervised fit sees held-out rows."""
    seed = cfg.robustness.audit.seed
    labels = train.label.to_numpy(dtype=np.int64)
    LOG.info("Encoding %d training rows once with frozen MiniLM on %s", len(train), device)
    vectors = _encode(train.text.tolist(), cfg, device)
    if len(vectors) != len(train) or not np.isfinite(vectors).all():
        raise ValueError("Invalid frozen training features")
    first = np.full((len(train), K), np.nan)
    second = np.full_like(first, np.nan)
    assigned = np.zeros(len(train), dtype=np.int64)
    for fold, (fit, holdout, sparse) in enumerate(
        baseline_folds(train, FOLDS, seed, cfg.baseline.c), start=1
    ):
        if (
            np.intersect1d(fit, holdout).size
            or assigned[holdout].any()
            or len(fit) + len(holdout) != len(labels)
        ):
            raise ValueError("Invalid or repeated held-out training rows")
        # The frozen encoder is shared. Only the fresh embed_lr logistic head learns from labels.
        head = make_baseline(seed, cfg.embed_lr.c)["clf"]
        head.fit(vectors[fit], labels[fit])
        if any(not np.array_equal(model.classes_, np.arange(K)) for model in (sparse, head)):
            raise ValueError("Unexpected class order in held-out probabilities")
        first[holdout] = sparse.predict_proba(train.iloc[holdout].text)
        second[holdout] = head.predict_proba(vectors[holdout])
        assigned[holdout] = fold
        LOG.info("Completed audit fold %d/%d with %d held-out rows", fold, FOLDS, len(holdout))
    if not assigned.all():
        raise ValueError("Missing out-of-fold predictions")
    return first, second, assigned


def diagnostic(splits: dict[str, pd.DataFrame], flagged: Ints, cfg: DictConfig) -> Record:
    """Fit two CPU references once with fixed settings, score both and discard their weights."""
    keep = np.ones(len(splits["train"]), dtype=bool)
    keep[flagged] = False
    result: Record = {"purpose": "Removal diagnostic only. No model selection or saved weights."}
    for name, train in (
        ("original", splits["train"]),
        ("without_flagged", splits["train"].iloc[keep]),
    ):
        if train.label.nunique() != K:
            raise ValueError("Removal would eliminate a class from the diagnostic fit")
        LOG.info("Diagnostic CPU fit %s on %d training rows", name, len(train))
        clf = make_baseline(cfg.seed, cfg.baseline.c)
        clf.fit(train.text, train.label)
        scores: Record = {"n_train": len(train)}
        for split in ("val", "test"):
            sample = splits[split]
            truth = sample.label.to_numpy(dtype=np.int64)
            predicted = np.asarray(clf.predict(sample.text), dtype=np.int64)
            scores[f"{split}_macro_f1"] = macro_f1(truth, predicted)
            if split == "test":
                matrix = confusion_matrix(truth, predicted, labels=range(K))
                scores["business_scitech_errors"] = int(matrix[2, 3] + matrix[3, 2])
        result[name] = scores
    result["delta"] = {
        k: result["without_flagged"][k] - result["original"][k]
        for k in ("val_macro_f1", "test_macro_f1")
    }
    return result


def _publish(
    cfg: DictConfig,
    manifest: Record,
    flags: pd.DataFrame,
    train: pd.DataFrame,
    summary: Record,
    comparison: Record,
) -> Path:
    """Log only text-free artifacts. Never log the human review file or its parent directory."""
    import mlflow

    output = evaluation_output(cfg, offline=True)
    table = output / "audit.csv"
    review_path = output / "audit_review.csv"
    path = output / "audit_manifest.json"
    with mlflow.start_run(run_name="label-audit") as active:
        manifest["mlflow_run"] = active.info.run_id
        mlflow.log_params({k: v for k, v in manifest.items() if isinstance(v, (str, int, float))})
        counts = summary["pair_counts"]
        metrics = {
            "flagged": len(flags),
            "flagged_rate": len(flags) / len(train),
            "business_to_scitech": counts[2][3],
            "scitech_to_business": counts[3][2],
            **{
                f"noise_class_{i}": summary["noise_rate_by_class"][label]
                for i, label in enumerate(LABELS)
            },
            "estimated_noise": summary["noise_rate"],
            **{
                f"{name}.{split}_macro_f1": comparison[name][f"{split}_macro_f1"]
                for name in ("original", "without_flagged", "delta")
                for split in ("val", "test")
            },
        }
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        flags.to_csv(table, index=False, mode="x")
        review = flags.head(REVIEW_SIZE).copy()
        review["text"] = train.iloc[review.train_id.to_numpy(dtype=np.int64)].text.tolist()
        review["human_label"] = ""
        review.to_csv(review_path, index=False, mode="x", encoding="utf-8-sig")
        save_json(
            path,
            {
                **manifest,
                "summary": summary,
                "diagnostic": comparison,
                "review_rows": len(review),
                "files": {p.name: digest(p) for p in (table, review_path)},
            },
        )
        for artifact in (table, path):
            mlflow.log_artifact(str(artifact))
    LOG.info("Flagged %d/%d training rows. Saved audit under %s", len(flags), len(train), output)
    return path


def run(cfg: DictConfig, *, smoke: bool) -> Path:
    """Read the verified splits, freeze training flags, then run the removal diagnostic."""
    output = _output(cfg, smoke)
    device = _settings(cfg)
    opts = cfg.robustness.audit
    splits = pipeline.load_splits(cfg)
    train = splits["train"]
    processed = Path(cfg.data.root) / "processed"
    source = processed / "manifest.json"
    dataset = digest(source)
    meta = read_json(source)
    manifest: Record = {
        "profile": "smoke" if smoke else "full",
        "dataset_sha256": dataset,
        "splits": {
            key: {
                "rows": len(frame),
                "sha256": meta["splits"][key]["sha256"],
                "view_sha256": view_sha256(frame),
            }
            for key, frame in splits.items()
        },
        "classes": LABELS,
        "folds": FOLDS,
        "seed": opts.seed,
        "split_seed": cfg.seed,
        "self_confidence": opts.self_confidence,
        "agreement": opts.agreement,
        "baseline_c": cfg.baseline.c,
        "embed_lr_c": cfg.embed_lr.c,
        "encoder": cfg.embed_lr.id,
        "revision": MINILM_REVISION,
        "encoder_sha256": REVISIONS[MINILM_REVISION][2],
        "max_length": cfg.embed_lr.max_length,
        "encoder_device": device,
        "fit_device": "cpu",
        "train_id": "Zero-based position in the verified processed training split",
        "score": "1 - mean of the two out-of-fold given-label probabilities",
        "joint": "Rows are given labels, columns are inferred labels in classes order.",
    }
    with threadpool_limits(limits=2):
        sparse, dense, folds = out_of_fold(train, cfg, device)
        flags, summary = audit_scores(
            train.label.to_numpy(dtype=np.int64),
            sparse,
            dense,
            self_confidence=opts.self_confidence,
            agreement=opts.agreement,
        )
        flagged = flags.train_id.to_numpy(dtype=np.int64)
        flags.insert(1, "fold", folds[flagged])
        manifest["folds_sha256"] = hashlib.sha256(folds.astype("<i8").tobytes()).hexdigest()
        manifest["fold_sizes"] = np.bincount(folds)[1:].tolist()
        LOG.info("Fixed %d audit flags using only training folds", len(flags))
        comparison = diagnostic(splits, flagged, cfg)
    if digest(source) != dataset or not pipeline._valid_cache(processed, pipeline._inputs(cfg)):
        raise ValueError("Source snapshot changed during audit")
    cfg = cfg.copy()
    cfg.output = str(output)
    output.mkdir(parents=True, exist_ok=False)
    return _publish(cfg, manifest, flags, train, summary, comparison)
