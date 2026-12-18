"""Stable benchmark contracts for model comparison and MLflow tracking."""

from __future__ import annotations

import hashlib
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

from src.evaluation.metrics import K
from src.evaluation.pareto import LATENCY_METHOD
from src.models.assets import DEBERTA_TOKENIZER_SHA, REVISIONS, SPM_SHA, VOCAB_SHA
from src.models.classical import make_baseline
from src.utils.config import LLM_VARIANTS, ONCE_MODELS, digest, model_dir, save_json, training_seed

LOG = logging.getLogger(__name__)


def view_sha256(frame: pd.DataFrame) -> str:
    """Fingerprint the ordered texts and labels used, including in-memory smoke subsets."""
    rows = pd.util.hash_pandas_object(frame[["text", "label"]], index=False)
    return hashlib.sha256(rows.to_numpy().tobytes()).hexdigest()


def latency(call: Callable[[], Any], repeats: int) -> dict[str, float]:
    """Warm up, then report median and tail latency for a single example."""
    warmups = 3
    for _ in range(warmups):
        call()
    times = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        call()
        times.append((time.perf_counter_ns() - started) / 1e6)
    return {
        "latency_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "bench_runs": len(times),
        "warmup_runs": warmups,
    }


def record(
    cfg: DictConfig,
    name: str,
    splits: dict[str, pd.DataFrame],
    pred: dict[str, np.ndarray],
    stats: dict[str, Any],
    weights: Path | None,
    *,
    generation: dict[str, str | int | float] | None = None,
) -> None:
    import mlflow

    hard = name in LLM_VARIANTS
    if hard != (weights is None) or hard != (generation is not None):
        raise ValueError("Expected generation metadata for LLMs and fitted weights otherwise")
    folder = model_dir(cfg, name)
    folder.mkdir(exist_ok=True, parents=True)
    kind = "predictions" if hard else "logits"
    with (folder / "predictions.npz.tmp").open("wb") as output:
        np.savez_compressed(
            output,
            allow_pickle=False,
            val_labels=splits["val"].label.to_numpy(),
            test_labels=splits["test"].label.to_numpy(),
            **{f"{key}_{kind}": pred[key] for key in ("val", "test")},
        )
    os.replace(folder / "predictions.npz.tmp", folder / "predictions.npz")
    stats["version"] = digest(weights if weights is not None else folder / "predictions.npz")
    stats["dataset"] = digest(Path(cfg.data.root) / "processed/manifest.json")
    stats["val_macro_f1"] = float(
        f1_score(
            splits["val"].label,
            pred["val"] if hard else pred["val"].argmax(1),
            labels=range(K),
            average="macro",
            zero_division=0,
        )
    )
    # Only label timings that came from the model benchmark, never infer counts from config.
    timing: dict[str, str | int] = {}
    if (
        stats.get("latency_ms") is not None
        and {"bench_runs", "warmup_runs"} <= stats.keys()
        and (not hard or stats.get("backend") == "local")
    ):
        timing = {
            "latency_method": LATENCY_METHOD,
            "bench_runs": stats["bench_runs"],
            "warmup_runs": stats["warmup_runs"],
        }
        stats["latency_method"] = LATENCY_METHOD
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
    params: dict[str, str | int | float] = {
        "model": name,
        "seed": cfg.seed if name in ONCE_MODELS else training_seed(cfg),
        "split_seed": cfg.seed,
        "dataset": stats["dataset"],
        "batch": stats.get("batch_size", 0),
        **timing,
    }
    if cfg.get("run_seed") is not None:
        for split, frame in splits.items():
            params[f"{split}_view_sha256"] = view_sha256(frame)
    if generation is not None:
        params.update(generation, predictions_sha256=stats["version"])
    else:
        params["weights"] = stats["version"]
    if name == "embed_lr":
        params.update(
            c=cfg.embed_lr.c,
            max_length=cfg.embed_lr.max_length,
            pooling="masked_mean_l2",
            encoder_device=stats["device"],
        )
    elif not hard:
        params.update(lr=cfg.train.lr.get(name, 0), epochs=cfg.train.epochs)
    if name in ("bert", "lora", "distilbert", "deberta", "embed_lr"):
        spec = cfg[name]
        config_sha, _, weights_sha = REVISIONS[spec.revision]
        params.update(
            backbone=spec.id,
            revision=spec.revision,
            backbone_sha256=weights_sha,
            config_sha256=config_sha,
            vocab_sha256=SPM_SHA if name == "deberta" else VOCAB_SHA,
        )
        if name == "deberta":
            params["tokenizer_config_sha256"] = DEBERTA_TOKENIZER_SHA
        if name in ("lora", "distilbert", "deberta"):
            params.update(lora_rank=spec.rank, lora_alpha=spec.alpha)
        if name in ("distilbert", "deberta"):
            params["lora_targets"] = ",".join(spec.targets)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        manifest: dict[str, Any] = {"mlflow_run": run.info.run_id, **params}
        if hard:
            manifest["usage"] = {
                key: stats[key]
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cost_usd",
                    "cache_hits",
                    "val_unparseable",
                    "test_unparseable",
                )
            }
        save_json(folder / "run.json", manifest)
        mlflow.log_metrics({k: float(v) for k, v in stats.items() if isinstance(v, (float, int))})
        for path in ("run.json", "stats.json", "config.json", "history.json"):
            if (folder / path).exists():
                mlflow.log_artifact(str(folder / path))
    LOG.info(
        "%s validation macro-F1 %.4f, %.2f s", name, stats["val_macro_f1"], stats["train_seconds"]
    )


def baseline(cfg: DictConfig, splits: dict[str, pd.DataFrame], name: str = "baseline") -> None:
    """Fit a linear head on training rows and time the complete pipeline on CPU."""
    if name not in ("baseline", "embed_lr"):
        raise ValueError(f"Unknown linear model: {name}")
    folder = model_dir(cfg, name)
    folder.mkdir(exist_ok=True, parents=True)
    encoder = None
    frozen = 0
    stats: dict[str, Any] = {}
    if name == "embed_lr":
        import torch

        from src.models.embeddings import SentenceEncoder

        encoder = SentenceEncoder(cfg.embed_lr)
        if torch.cuda.is_available():
            encoder.model.cuda()
        frozen = sum(p.numel() for p in encoder.model.parameters())
        stats.update(batch_size=encoder.batch_size, device=str(encoder.model.device))
        LOG.info("Encoding articles with frozen %s on %s", cfg.embed_lr.id, stats["device"])
    model = make_baseline(cfg.seed, cfg[name].c, encoder=encoder)
    with threadpool_limits(limits=2):
        start = time.perf_counter()
        model.fit(splits["train"].text, splits["train"].label)
        elapsed = time.perf_counter() - start
        pred = {k: model.decision_function(splits[k].text) for k in ("val", "test")}
        if encoder is not None:
            # Serialize the same CPU encoder that is used in the end-to-end benchmark.
            encoder.model.cpu()
        timing = latency(
            lambda: model.decision_function([splits["test"].text.iloc[0]]), cfg.eval.bench_runs
        )
    trainable = int(model["clf"].coef_.size + model["clf"].intercept_.size)
    path = folder / "pipeline.joblib"
    joblib.dump(model, path)
    record(
        cfg,
        name,
        splits,
        pred,
        {
            "train_seconds": elapsed,
            "params": frozen + trainable,
            "trainable_params": trainable,
            **stats,
            **timing,
        },
        path,
    )
