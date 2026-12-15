"""Configuration merging, reproducibility and atomic metadata writes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("baseline", "cnn", "bert", "lora", "student")


def config(smoke: bool = False, overrides: list[str] | None = None) -> DictConfig:
    """Fail fast on misspelled overrides or incompatible execution settings."""
    cfg = OmegaConf.load(ROOT / "configs/default.yaml")
    assert isinstance(cfg, DictConfig)
    OmegaConf.set_struct(cfg, True)
    if smoke:
        cfg.merge_with(OmegaConf.load(ROOT / "configs/smoke.yaml"))
    cfg.merge_with_dotlist(overrides or [])
    train = cfg.train
    if (
        min(
            train.batch_size,
            train.accumulation,
            train.epochs,
            train.patience,
            cfg.eval.bench_runs,
            cfg.tune.trials,
            cfg.tune.epochs,
        )
        < 1
    ):
        raise ValueError("Batch, epoch and trial counts must be positive")
    if not 8 <= train.max_length <= 512 or not (0 <= train.ema < 1):
        raise ValueError("Invalid sequence length or EMA decay")
    if not 0 <= train.warmup < 1 or not 0 <= train.augment_prob <= 1:
        raise ValueError("Warmup and augmentation must be fractions")
    if (
        train.temperature <= 0
        or not 0 <= train.soft_weight <= 1
        or train.teacher not in ("bert", "lora")
    ):
        raise ValueError("Invalid distillation settings")
    if train.precision not in ("auto", "bf16", "fp16", "no") or train.compile not in (
        "auto",
        True,
        False,
    ):
        raise ValueError("Invalid precision or compile setting")
    return cfg


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def model_dir(cfg: DictConfig, name: str) -> Path:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}")
    return Path(cfg.output) / "models" / name
