"""Stable benchmark contracts for model comparison and MLflow tracking."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from src.models.classical import make_baseline
from src.utils.config import digest, model_dir, save_json

LOG = logging.getLogger(__name__)


def latency(call: Callable[[], Any], repeats: int) -> dict[str, float]:
    """Warm up, then report median and tail latency for a single example."""
    for _ in range(3):
        call()
    times = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        call()
        times.append((time.perf_counter_ns() - started) / 1e6)
    return {"latency_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def record(
    cfg: DictConfig,
    name: str,
    splits: dict[str, pd.DataFrame],
    pred: dict[str, np.ndarray],
    stats: dict[str, Any],
    weights: Path,
) -> None:
    import mlflow

    folder = weights.parent
    with (folder / "predictions.npz.tmp").open("wb") as output:
        np.savez_compressed(
            output,
            val_logits=pred["val"],
            test_logits=pred["test"],
            val_labels=splits["val"].label.to_numpy(),
            test_labels=splits["test"].label.to_numpy(),
        )
    os.replace(folder / "predictions.npz.tmp", folder / "predictions.npz")
    stats["version"] = digest(weights)
    stats["dataset"] = digest(Path(cfg.data.root) / "processed/manifest.json")
    stats["val_macro_f1"] = float(
        f1_score(splits["val"].label, pred["val"].argmax(1), average="macro")
    )
    save_json(folder / "stats.json", stats)
    # Credentials belong in the environment and must not be copied into MLflow.
    snapshot = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(snapshot, dict)
    snapshot.pop("tracking", None)
    save_json(folder / "config.json", snapshot)
    db = (Path(cfg.output) / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(
        cfg.tracking.uri or os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{db}"
    )
    mlflow.set_experiment(cfg.tracking.experiment)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(
            {
                "model": name,
                "seed": cfg.seed,
                "dataset": stats["dataset"],
                "weights": stats["version"],
                "lr": cfg.train.lr.get(name, 0),
                "epochs": cfg.train.epochs,
                "batch": stats.get("batch_size", 0),
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in stats.items() if isinstance(v, (float, int))})
        for path in ("stats.json", "config.json", "history.json"):
            if (folder / path).exists():
                mlflow.log_artifact(str(folder / path))
        save_json(folder / "run.json", {"mlflow_run": run.info.run_id})
    LOG.info(
        "%s validation macro-F1 %.4f, %.2f s", name, stats["val_macro_f1"], stats["train_seconds"]
    )


def baseline(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> None:
    folder = model_dir(cfg, "baseline")
    folder.mkdir(exist_ok=True, parents=True)
    model = make_baseline(cfg.seed, cfg.baseline.c)
    with threadpool_limits(limits=2):
        start = time.perf_counter()
        model.fit(splits["train"].text, splits["train"].label)
        elapsed = time.perf_counter() - start
        pred = {k: model.decision_function(splits[k].text) for k in ("val", "test")}
        timing = latency(
            lambda: model.decision_function([splits["test"].text.iloc[0]]), cfg.eval.bench_runs
        )
    params = model["clf"].coef_.size + model["clf"].intercept_.size
    path = folder / "pipeline.joblib"
    joblib.dump(model, path)
    record(
        cfg,
        "baseline",
        splits,
        pred,
        {
            "train_seconds": elapsed,
            "params": int(params),
            "trainable_params": int(params),
            **timing,
        },
        path,
    )
