"""Deterministic token batches and aligned distillation targets."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
from transformers import PreTrainedTokenizerBase

from src.data.pipeline import augment
from src.utils.config import digest, model_dir, read_json, training_seed


def encode(
    tokenizer: PreTrainedTokenizerBase, texts: list[str], length: int
) -> tuple[Tensor, Tensor]:
    batches = [
        tokenizer(
            texts[i : i + 2048],
            padding="max_length",
            truncation=True,
            max_length=length,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        for i in range(0, len(texts), 2048)
    ]
    return torch.cat([b["input_ids"] for b in batches]), torch.cat(
        [b["attention_mask"] for b in batches]
    )


def batch_data(
    frame: pd.DataFrame,
    tok: PreTrainedTokenizerBase,
    cfg: DictConfig,
    *,
    training: bool = False,
    student: bool = False,
) -> TensorDataset:
    texts = frame.text.tolist()
    logits = torch.zeros(len(texts), 4)
    if student and training:
        teacher = model_dir(cfg, cfg.train.teacher)
        meta = teacher / "stats.json"
        if not meta.exists() or not (teacher / "soft_targets.npy").is_file():
            raise FileNotFoundError("Train the configured teacher before the student")
        stats = read_json(meta)
        if stats["dataset"] != digest(Path(cfg.data.root) / "processed/manifest.json"):
            raise ValueError("Teacher trained on a different snapshot or split")
        if read_json(teacher / "config.json")["train"]["teacher"] != cfg.train.teacher:
            raise ValueError("Retrain this model as the configured distillation teacher")
        if stats["version"] != digest(teacher / "best.safetensors"):
            raise ValueError("Teacher version does not match the saved weights")
        expected = stats.get("soft_targets_sha256")
        if expected is not None and digest(teacher / "soft_targets.npy") != expected:
            raise ValueError("Teacher prediction checksum failed")
        logits = torch.from_numpy(np.load(teacher / "soft_targets.npy", allow_pickle=False))
        if logits.shape != (len(texts), 4) or not torch.isfinite(logits).all():
            raise ValueError("Teacher predictions do not match training rows")
    elif training:
        rng = random.Random(training_seed(cfg))
        texts = [augment(t, rng) if rng.random() < cfg.train.augment_prob else t for t in texts]
    ids, mask = encode(tok, texts, cfg.train.max_length)
    return TensorDataset(ids, mask, torch.tensor(frame.label.tolist(), dtype=torch.long), logits)


def loader(data: TensorDataset, size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(
        data, batch_size=size, shuffle=shuffle, num_workers=0, pin_memory=torch.cuda.is_available()
    )
