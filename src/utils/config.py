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
FITTED_MODELS = ("baseline", "cnn", "bert", "lora", "student", "distilbert", "deberta", "embed_lr")
MODELS = (*FITTED_MODELS, "llm")
LLM_VARIANTS = ("llm_zero", "llm_few")
RESULT_MODELS = (*FITTED_MODELS, *LLM_VARIANTS)
ONCE_MODELS = ("baseline", "embed_lr", "llm_zero")
NEURAL_MODELS = tuple(name for name in FITTED_MODELS if name not in ONCE_MODELS)
ADAPTER_TARGETS = {
    "distilbert": ("q_lin", "k_lin", "v_lin", "out_lin"),
    "deberta": ("query_proj", "key_proj", "value_proj"),
}


def training_seed(cfg: DictConfig) -> int:
    """Keep the dataset seed independent of the optional per-run training seed."""
    return int(cfg.seed if cfg.get("run_seed") is None else cfg.run_seed)


def config(smoke: bool = False, overrides: list[str] | None = None) -> DictConfig:
    """Fail fast on misspelled overrides or incompatible execution settings."""
    cfg = OmegaConf.load(ROOT / "configs/default.yaml")
    assert isinstance(cfg, DictConfig)
    OmegaConf.set_struct(cfg, True)
    if smoke:
        cfg.merge_with(OmegaConf.load(ROOT / "configs/smoke.yaml"))
    cfg.merge_with_dotlist(overrides or [])
    seeds = cfg.multiseed.seeds
    if not OmegaConf.is_list(seeds) or len(seeds) < 2:
        raise ValueError("multiseed.seeds must contain at least two training seeds")
    run_seed = cfg.seed if cfg.run_seed is None else cfg.run_seed
    for number in [*seeds, cfg.multiseed.bootstrap_seed, run_seed]:
        if type(number) is not int or not 0 <= number < 2**32:
            raise ValueError("Training and bootstrap seeds must be unsigned 32-bit integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("multiseed.seeds must be unique")
    train = cfg.train
    llm = cfg.llm
    if smoke and llm.backend != "mock":
        raise ValueError("Smoke requires llm.backend=mock")
    if not smoke and llm.backend not in ("local", "api"):
        raise ValueError("llm.backend must be local or api outside smoke mode")
    for key, lower, upper in (
        ("shots_per_class", 1, 3),
        ("article_chars", 64, 1024),
        ("max_new_tokens", 4, 32),
    ):
        if type(llm[key]) is not int or not lower <= llm[key] <= upper:
            raise ValueError(f"llm.{key} must be an integer from {lower} to {upper}")
    embed = cfg.embed_lr
    if type(embed.c) not in (int, float) or not 0 < embed.c < float("inf"):
        raise ValueError("embed_lr.c must be finite and positive")
    if type(embed.batch_size) is not int or embed.batch_size < 1:
        raise ValueError("embed_lr.batch_size must be a positive integer")
    if type(embed.max_length) is not int or not 8 <= embed.max_length <= 256:
        raise ValueError("embed_lr.max_length must be an integer from 8 to 256")
    for name, allowed in ADAPTER_TARGETS.items():
        spec = cfg[name]
        if any(type(x) is not int or x < 1 for x in (spec.rank, spec.alpha)):
            raise ValueError(f"{name} LoRA rank and alpha must be positive integers")
        if (
            not OmegaConf.is_list(spec.targets)
            or not spec.targets
            or any(t not in allowed for t in spec.targets)
            or len(set(spec.targets)) != len(spec.targets)
        ):
            raise ValueError(
                f"{name}.targets must list unique attention projections from {allowed}"
            )
        lr = train.lr[name]
        if type(lr) not in (int, float) or not 0 < lr < float("inf"):
            raise ValueError(f"train.lr.{name} must be finite and positive")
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
    if name not in RESULT_MODELS:
        raise ValueError(f"Unknown model {name!r}")
    return Path(cfg.output) / "models" / name
