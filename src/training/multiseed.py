"""Compare training seeds on one pre-existing, verified AG News snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from filelock import FileLock
from omegaconf import DictConfig, OmegaConf

from scripts.report import write_multiseed
from src.data.pipeline import LABELS, load_splits
from src.evaluation.multiseed import summarize
from src.training.distributed import launch
from src.training.records import baseline, view_sha256
from src.utils.config import (
    LLM_VARIANTS,
    NEURAL_MODELS,
    ONCE_MODELS,
    RESULT_MODELS,
    config,
    digest,
    model_dir,
    read_json,
    save_json,
)

LOG = logging.getLogger(__name__)
Frames = dict[str, pd.DataFrame]
RUN_FILES = ("stats.json", "predictions.npz", "run.json", "config.json")


def suite_config(smoke: bool, overrides: list[str]) -> DictConfig:
    """Reuse the smoke model settings, but always read the real data/ manifest."""
    output = "runs/multiseed-smoke" if smoke else "runs/multiseed"
    cfg = config(smoke, [f"output={output}", *overrides])
    if cfg.seed != 42 or cfg.data != config(smoke).data:
        raise ValueError("multiseed fixes seed=42 and the existing data/ split")
    cfg.data = config().data
    if cfg.multiseed.seeds[0] != cfg.seed:
        raise ValueError("multiseed.seeds must start with the reference seed 42")
    if type(cfg.eval.bootstrap) is not int or cfg.eval.bootstrap < 1:
        raise ValueError("eval.bootstrap must be a positive integer")
    return cfg


def fixed_splits(cfg: DictConfig, smoke: bool) -> Frames:
    """Verify all file hashes before reading. Never call prepare or repartition."""
    frames = load_splits(cfg)
    if not smoke:
        return frames
    limits = config(True).data
    # Take a stable, class-balanced view of each split in its original row order.
    return {
        key: frame.groupby("label", sort=False)
        .head(limits[f"{key}_limit"] // len(LABELS))
        .reset_index(drop=True)
        for key, frame in frames.items()
    }


def _plan(cfg: DictConfig, model: str) -> dict[int, list[str]]:
    selected = {"baseline"}
    if model == "all":
        selected.update(RESULT_MODELS)
    elif model == "neural":
        selected.update(NEURAL_MODELS)
    elif model == "llm":
        selected.update(LLM_VARIANTS)
    else:
        selected.add(model)
    if "student" in selected:
        selected.add(cfg.train.teacher)
    return {
        seed: [
            name
            for name in RESULT_MODELS
            if name in selected and (seed == cfg.seed or name not in ONCE_MODELS)
        ]
        for seed in cfg.multiseed.seeds
    }


def _manifest(cfg: DictConfig, frames: Frames, model: str, smoke: bool) -> dict[str, Any]:
    path = Path(cfg.data.root) / "processed/manifest.json"
    source = read_json(path)
    # External evaluation settings do not affect the Phase 1 training/resume contract.
    training = OmegaConf.masked_copy(cfg, [str(key) for key in cfg if key != "robustness"])
    settings = OmegaConf.to_yaml(training, resolve=True, sort_keys=True)
    return {
        "model": model,
        "smoke": smoke,
        "split_seed": cfg.seed,
        "seeds": list(cfg.multiseed.seeds),
        "bootstrap_seed": cfg.multiseed.bootstrap_seed,
        "resamples": cfg.eval.bootstrap,
        "dataset": digest(path),
        "config_sha256": hashlib.sha256(settings.encode()).hexdigest(),
        "splits": {
            name: {
                "sha256": source["splits"][name]["sha256"],
                "rows": len(frame),
                "view_sha256": view_sha256(frame),
            }
            for name, frame in frames.items()
        },
    }


def _open_suite(root: Path, manifest: dict[str, Any], resume: bool) -> None:
    """Reject foreign directories and incompatible resumes before writing anything."""
    path = root / "manifest.json"
    if resume:
        if not path.is_file() or read_json(path) != manifest:
            raise ValueError("Resume requires the original multi-seed plan, settings and data")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty. Use --resume or a fresh --set output=...")
    else:
        save_json(path, manifest)


def _completed(folder: Path) -> bool:
    marker = folder / "completed.json"
    if not marker.exists():
        return False
    hashes = read_json(marker)
    if set(hashes) != set(RUN_FILES):
        raise ValueError(f"Invalid completion record in {folder}")
    for name, checksum in hashes.items():
        path = folder / name
        if not path.is_file() or digest(path) != checksum:
            raise ValueError(f"Completed run has missing or corrupt output: {path}")
    return True


def _finish(folder: Path) -> None:
    # The marker comes after record() and the MLflow transaction have finished.
    save_json(folder / "completed.json", {name: digest(folder / name) for name in RUN_FILES})


def _train_seed(
    cfg: DictConfig, frames: Frames, names: list[str], args: argparse.Namespace
) -> None:
    pending = [name for name in names if not _completed(model_dir(cfg, name))]
    for name in pending:
        if name in LLM_VARIANTS:
            continue
        folder = model_dir(cfg, name)
        LOG.info("Running %s with training seed %d, split seed %d", name, cfg.run_seed, cfg.seed)
        if name in ("baseline", "embed_lr"):
            baseline(cfg, frames, name)
        else:
            resume = args.resume and (folder / "checkpoints/last.json").is_file()
            replicas = torch.cuda.device_count()
            if replicas > 1:
                overrides = [
                    *args.overrides,
                    f"output={json.dumps(cfg.output)}",
                    f"run_seed={cfg.run_seed}",
                ]
                launch(cfg, name, replicas, args.smoke, resume, overrides, multiseed=True)
            else:
                from src.training.engine import fit

                fit(cfg, name, frames, resume=resume)
        _finish(folder)
    variants = tuple(name for name in pending if name in LLM_VARIANTS)
    if variants:
        from src.training.llm import run_llm

        run_llm(cfg, frames, variants)
        for name in variants:
            _finish(model_dir(cfg, name))


def run_suite(args: argparse.Namespace) -> None:
    """Run a resumable plan with independent checkpoints, teachers and MLflow stores."""
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    cfg = suite_config(args.smoke, args.overrides)
    frames = fixed_splits(cfg, args.smoke)
    if args.worker:
        from src.training.engine import fit

        fit(cfg, args.model, frames, resume=args.resume)
        return
    if cfg.run_seed is not None:
        raise ValueError("Use multiseed.seeds instead of overriding run_seed")
    root = Path(cfg.output)
    root.parent.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(cfg, frames, args.model, args.smoke)
    runs: dict[str, dict[int, Path]] = {}
    with FileLock(str(root.with_name(root.name + ".lock")), timeout=0):
        _open_suite(root, manifest, args.resume)
        for seed, names in _plan(cfg, args.model).items():
            run = cfg.copy()
            run.run_seed = seed
            run.output = (root / f"seed-{seed}").as_posix()
            # MLflow exports set_tracking_uri() for subprocesses. Do not let the
            # first seed's local SQLite path become an override for later seeds.
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
            try:
                _train_seed(run, frames, names, args)
            finally:
                if tracking_uri is None:
                    os.environ.pop("MLFLOW_TRACKING_URI", None)
                else:
                    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
            for name in names:
                runs.setdefault(name, {})[seed] = model_dir(run, name)
        if _manifest(cfg, fixed_splits(cfg, args.smoke), args.model, args.smoke) != manifest:
            raise ValueError("Dataset changed during multi-seed evaluation")
        scores = summarize(cfg, frames, runs)
        write_multiseed(root, manifest)
        LOG.info("Multi-seed comparison in %s\n%s", root.resolve(), scores.to_string(index=False))
