"""Single-process or Accelerate DDP training with epoch-boundary recovery."""

from __future__ import annotations

import gc
import hashlib
import logging
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, set_seed
from omegaconf import DictConfig, OmegaConf, open_dict
from safetensors.torch import load_file
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import get_cosine_schedule_with_warmup
from trl.trainer.utils import selective_log_softmax

from src.models.neural import build, forward, tokenizer
from src.training.batches import batch_data, loader
from src.training.distributed import report_oom
from src.training.records import latency, record
from src.training.state import EMA, best_weights, checkpoint, restore
from src.utils.config import digest, model_dir, read_json, save_json, training_seed

LOG = logging.getLogger(__name__)


def precision(mode: str) -> str:
    if mode != "auto":
        if mode == "fp16" and not torch.cuda.is_available():
            raise ValueError("Use bf16 or no mixed precision on CPU")
        return mode
    if torch.cuda.is_available():
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "no"


def loss_fn(
    logits: Tensor, labels: Tensor, teacher: Tensor | None, temp: float, alpha: float
) -> Tensor:
    """Combine label cross-entropy and temperature-corrected teacher KL."""
    logits = logits.float()
    if teacher is None:
        return F.cross_entropy(logits, labels)
    # Group the entire minibatch as one sequence for TRL's fused row reduction.
    hard = -selective_log_softmax(logits[None], labels[None]).mean()
    soft = F.kl_div(
        F.log_softmax(logits / temp, dim=-1),
        F.softmax(teacher.float() / temp, dim=-1),
        reduction="batchmean",
    )
    return (1 - alpha) * hard + alpha * temp**2 * soft


@torch.no_grad()
def validate(acc: Accelerator, model: nn.Module, batches: DataLoader) -> float:
    model.eval()
    scores, targets = [], []
    for ids, mask, y, _ in batches:
        output, truth = acc.gather_for_metrics((forward(model, ids, mask).float(), y))
        scores.append(output.cpu())
        targets.append(truth.cpu())
    return float(
        f1_score(
            torch.cat(targets).numpy(),
            torch.cat(scores).argmax(1).numpy(),
            average="macro",
            zero_division=0,
        )
    )


@torch.inference_mode()
def predict(model: nn.Module, data: TensorDataset, size: int, device: torch.device) -> np.ndarray:
    model.eval()
    result = [
        forward(model, ids.to(device), mask.to(device)).float().cpu()
        for ids, mask, _, _ in loader(data, size)
    ]
    return torch.cat(result).numpy()


def signature(cfg: DictConfig, name: str, world: int) -> str:
    # Extra learning rates must not invalidate checkpoints of earlier models.
    training = cfg.train.copy()
    with open_dict(training.lr):
        for adapter in ("distilbert", "deberta"):
            if name != adapter:
                training.lr.pop(adapter, None)
    settings = [
        name,
        training_seed(cfg),
        world,
        OmegaConf.to_yaml(training, sort_keys=True),
        cfg.bert.revision,
        cfg.lora.revision,
        cfg.lora.rank,
        cfg.lora.alpha,
        digest(Path(cfg.data.root) / "processed/manifest.json"),
    ]
    if cfg.get("run_seed") is not None:
        settings.append(("fixed-split", cfg.seed))
    if name in ("distilbert", "deberta"):
        settings.append(OmegaConf.to_yaml(cfg[name], sort_keys=True))
    if name == "student":
        settings.append(digest(model_dir(cfg, cfg.train.teacher) / "soft_targets.npy"))
    return hashlib.sha256(str(settings).encode()).hexdigest()


def run_epoch(
    acc: Accelerator,
    model: nn.Module,
    core: nn.Module,
    opt: torch.optim.Optimizer,
    scheduler: Any,
    batches: DataLoader,
    ema: EMA,
    student: bool,
    cfg: DictConfig,
) -> float:
    model.train()
    running = torch.zeros(2, device=acc.device)
    opt.zero_grad(set_to_none=True)
    for ids, mask, y, teacher in batches:
        with acc.accumulate(model):
            with acc.autocast():
                loss = loss_fn(
                    forward(model, ids, mask),
                    y,
                    teacher if student else None,
                    cfg.train.temperature,
                    cfg.train.soft_weight,
                )
            acc.backward(loss)
            if acc.sync_gradients:
                acc.clip_grad_norm_(model.parameters(), cfg.train.clip)
            opt.step()
            if acc.sync_gradients and not acc.optimizer_step_was_skipped:
                scheduler.step()
                ema.update(core)
            opt.zero_grad(set_to_none=True)
        running[0] += loss.detach() * len(y)
        running[1] += len(y)
    running = acc.reduce(running, reduction="sum")
    mean = float(running[0] / running[1])
    if not math.isfinite(mean):
        raise FloatingPointError("Non-finite training loss, refusing to checkpoint")
    return mean


def _fit(
    cfg: DictConfig,
    name: str,
    splits: dict[str, pd.DataFrame],
    resume: bool,
    size: int,
    accumulation: int,
    trial: optuna.Trial | None,
) -> float:
    t = cfg.train
    use_compile = (
        torch.cuda.is_available() and platform.system() == "Linux"
        if t.compile == "auto"
        else bool(t.compile)
    )
    amp = precision(t.precision)
    acc = Accelerator(
        gradient_accumulation_steps=accumulation,
        mixed_precision=amp,
        dynamo_backend="inductor" if use_compile else "no",
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=True, data_seed=training_seed(cfg)
        ),
    )
    set_seed(training_seed(cfg))
    tok = tokenizer(cfg, name)
    student = name == "student"
    folder = model_dir(cfg, name)
    folder.mkdir(parents=True, exist_ok=True)
    train = batch_data(splits["train"], tok, cfg, training=True, student=student)
    val = batch_data(splits["val"], tok, cfg)
    net = build(name, cfg, len(tok))
    if cfg.get("run_seed") is not None:
        # Keep dropout and other post-initialization randomness on a common stream.
        # The Accelerate sampler and word deletion use their own training seeds.
        set_seed(cfg.seed)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=t.lr[name], weight_decay=t.weight_decay
    )
    model, opt, train_dl, val_dl = acc.prepare(
        net, opt, loader(train, size, True), loader(val, size)
    )
    core = acc.unwrap_model(model, keep_torch_compile=False)
    total = math.ceil(len(train_dl) / accumulation) * t.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(total * t.warmup), total)
    ema = EMA(core, t.ema)
    acc.register_for_checkpointing(sched, ema)
    key = signature(cfg, name, acc.num_processes)
    state: dict[str, Any] = {
        "signature": key,
        "epoch": 0,
        "best": -1.0,
        "stale": 0,
        "history": [],
        "seconds": 0.0,
        "size": size,
        "accumulation": accumulation,
    }
    if resume:
        state = restore(acc, folder, key)
    weights = folder / "best.safetensors"
    if acc.is_main_process:
        LOG.info(
            "Training %s, %s, %s, batch=%d, accumulation=%d, replicas=%d",
            name,
            acc.device,
            amp,
            size,
            accumulation,
            acc.num_processes,
        )
    for epoch in range(state["epoch"], t.epochs):
        if state["stale"] >= t.patience:
            break
        started = time.perf_counter()
        train_dl.set_epoch(epoch)
        loss = run_epoch(acc, model, core, opt, sched, train_dl, ema, student, cfg)
        with ema.applied(core):
            f1 = validate(acc, model, val_dl)
            if f1 > state["best"]:
                state.update(best=f1, stale=0)
                if acc.is_main_process and trial is None:
                    best_weights(core, weights)
            else:
                state["stale"] += 1
        state.update(epoch=epoch + 1, size=size, accumulation=accumulation)
        state["seconds"] += time.perf_counter() - started
        state["history"].append(
            {"epoch": epoch + 1, "loss": loss, "val_macro_f1": f1, "lr": sched.get_last_lr()[0]}
        )
        if acc.is_main_process:
            LOG.info("%s epoch %d loss %.4f validation macro-F1 %.4f", name, epoch + 1, loss, f1)
        if trial is not None:
            trial.report(f1, epoch)
            if trial.should_prune():
                acc.free_memory()
                raise optuna.TrialPruned()
        else:
            checkpoint(acc, folder, state)
    if trial is None and acc.is_main_process:
        core.load_state_dict(load_file(str(weights)))
        core.eval()
        save_json(folder / "history.json", state["history"])
        scores = {
            "val": predict(core, val, size, acc.device),
            "test": predict(core, batch_data(splits["test"], tok, cfg), size, acc.device),
        }
        if name == t.teacher:
            # Teacher sees original, unaugmented training texts in immutable row order.
            targets = predict(core, batch_data(splits["train"], tok, cfg), size, acc.device)
            with (folder / "soft_targets.npy.tmp").open("wb") as stream:
                np.save(stream, targets, allow_pickle=False)
            os.replace(folder / "soft_targets.npy.tmp", folder / "soft_targets.npy")
        raw = acc.unwrap_model(model, keep_fp32_wrapper=False, keep_torch_compile=False)
        raw.cpu().eval()

        def single() -> Tensor:
            batch = tok(
                [splits["test"].text.iloc[0]],
                padding="max_length",
                max_length=t.max_length,
                truncation=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                return forward(raw, batch["input_ids"], batch["attention_mask"])

        timing = latency(single, cfg.eval.bench_runs)
        stats = {
            "train_seconds": state["seconds"],
            "batch_size": size,
            "accumulation": accumulation,
            "params": sum(p.numel() for p in raw.parameters()),
            "trainable_params": sum(p.numel() for p in raw.parameters() if p.requires_grad),
            "device": str(acc.device),
            "precision": amp,
            "world_size": acc.num_processes,
            "epochs_completed": state["epoch"],
            "compiled": use_compile,
            **timing,
        }
        if name == t.teacher:
            stats["soft_targets_sha256"] = digest(folder / "soft_targets.npy")
        if student:
            stats["teacher_version"] = read_json(model_dir(cfg, t.teacher) / "stats.json")[
                "version"
            ]
        record(cfg, name, splits, scores, stats, weights)
    acc.wait_for_everyone()
    acc.free_memory()
    return float(state["best"])


def fit(
    cfg: DictConfig,
    name: str,
    splits: dict[str, pd.DataFrame],
    resume: bool = False,
    trial: optuna.Trial | None = None,
) -> float:
    """Retry OOM from the last completed epoch, preserving effective batch where possible."""
    path = model_dir(cfg, name) / "checkpoints/last.json"
    previous = read_json(path) if resume else {}
    size = previous.get("size", cfg.train.batch_size)
    steps = previous.get("accumulation", cfg.train.accumulation)
    if os.getenv("NEWSBENCH_OOM"):
        size = int(os.getenv("NEWSBENCH_BATCH", size))
        steps = int(os.getenv("NEWSBENCH_ACCUMULATION", steps))
    # Avoid loading a checkpoint from an unrelated earlier invocation after first-batch OOM.
    before = path.stat().st_mtime_ns if path.exists() else None
    while True:
        try:
            return _fit(cfg, name, splits, resume, size, steps, trial)
        except torch.cuda.OutOfMemoryError:
            if size <= 1 or int(os.getenv("WORLD_SIZE", "1")) > 1:
                report_oom(size, steps)
                LOG.exception(
                    "OOM at batch %d. Last complete distributed checkpoint is preserved", size
                )
                raise
            smaller = max(1, size // 2)
            steps = math.ceil(size * steps / smaller)
            size = smaller
            resume = resume or (
                trial is None and path.exists() and path.stat().st_mtime_ns != before
            )
            LOG.warning(
                "OOM. Retrying with batch %d, accumulation %d, resume=%s", size, steps, resume
            )
        gc.collect()
        torch.cuda.empty_cache()
